import { ChangeEvent, useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  Download,
  ImagePlus,
  RefreshCw,
  Scissors,
  Upload,
  AlertCircle,
  ArrowRight,
  FileSpreadsheet,
  UserPlus,
} from 'lucide-react';
import { TEST_SCENES, TestScene } from '../data/testScenes';
import { DetectorProfile, faceDetectorService } from '../services/faceDetectorService';
import {
  ALL_EMOTIONS,
  BlendshapeMap,
  EmotionLabel,
  EmotionSmoother,
  getBarWidthClass,
  getEmotionBarClass,
  summarizeFrameEmotions,
} from '../utils/emotion';
import { DEFAULT_MATCH_THRESHOLD, KnownFaceRecord } from '../utils/faceRecognition';
import {
  DetectionHistoryRecord,
  formatTimestamp,
  serializeHistoryToCsv,
} from '../utils/history';
import {
  computeConfidenceStats,
  FpsMonitor,
  IoUFaceTracker,
  TrackedFaceDetection,
} from '../utils/tracker';

type FeedMode = 'idle' | 'webcam' | 'scene' | 'upload';

interface SavedFaceCrop {
  id: string;
  trackId: number;
  confidence: number;
  emotion?: EmotionLabel;
  emotionConfidence?: number;
  personName?: string;
  faceDescriptor?: number[];
  dataUrl: string;
  filename: string;
}

interface LiveDetectorViewProps {
  history: DetectionHistoryRecord[];
  knownFaces: KnownFaceRecord[];
  onAddKnownFace: (record: KnownFaceRecord) => void;
  onOpenKnownFaces: () => void;
  onLogHistory: (record: DetectionHistoryRecord) => void;
  onOpenFullHistory: () => void;
  onNotify: (message: string) => void;
}

export function LiveDetectorView({
  history,
  knownFaces,
  onAddKnownFace,
  onOpenKnownFaces,
  onLogHistory,
  onOpenFullHistory,
  onNotify,
}: LiveDetectorViewProps) {
  // Core canvas / media refs
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rawCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const sceneImageRef = useRef<HTMLImageElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Tracking & loop refs
  const trackerRef = useRef<IoUFaceTracker>(new IoUFaceTracker(0.3, 10));
  const emotionSmootherRef = useRef<EmotionSmoother>(new EmotionSmoother(0.48, 0.04));
  const neutralBaselineRef = useRef<BlendshapeMap | null>(null);
  const fpsMonitorRef = useRef<FpsMonitor>(new FpsMonitor(1000));
  const rafRef = useRef<number | null>(null);
  const sceneTimerRef = useRef<number | null>(null);
  const lastVideoTimeRef = useRef<number>(-1);
  const lastAutoLogRef = useRef<number>(0);
  const lastLoggedFaceCountRef = useRef<number>(-1);
  const currentDetectionsRef = useRef<TrackedFaceDetection[]>([]);
  const phaseRef = useRef<number>(0);

  // Feed & model state
  const [modelStatus, setModelStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [modelError, setModelError] = useState<string | null>(null);
  const [feedMode, setFeedMode] = useState<FeedMode>('scene');
  const [activeScene, setActiveScene] = useState<TestScene>(TEST_SCENES[0]);
  const [uploadedLabel, setUploadedLabel] = useState<string>('');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cameras, setCameras] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');

  // Settings state
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.4);
  const [detectorProfile, setDetectorProfile] = useState<DetectorProfile>('short-range-fast');
  const [scaleFactor, setScaleFactor] = useState<number>(0.75);
  const [enableTracking, setEnableTracking] = useState<boolean>(true);
  const [enableEmotions, setEnableEmotions] = useState<boolean>(true);
  const [enableIdentification, setEnableIdentification] = useState<boolean>(true);
  const [recognitionThreshold, setRecognitionThreshold] = useState<number>(DEFAULT_MATCH_THRESHOLD);
  const [showAllEmotions, setShowAllEmotions] = useState<boolean>(false);
  const [isNeutralCalibrated, setIsNeutralCalibrated] = useState<boolean>(false);
  const [showKeypoints, setShowKeypoints] = useState<boolean>(false);
  const [mirrorWebcam, setMirrorWebcam] = useState<boolean>(true);
  const [autoLogEnabled, setAutoLogEnabled] = useState<boolean>(true);

  // Live telemetry state
  const [faceCount, setFaceCount] = useState<number>(0);
  const [avgConfidence, setAvgConfidence] = useState<number>(0);
  const [maxConfidence, setMaxConfidence] = useState<number>(0);
  const [liveFps, setLiveFps] = useState<number>(0);
  const [peakFaces, setPeakFaces] = useState<number>(0);
  const [inferenceMs, setInferenceMs] = useState<number>(0);
  const [dominantEmotion, setDominantEmotion] = useState<EmotionLabel | null>(null);
  const [emotionAverages, setEmotionAverages] = useState<Array<{ label: EmotionLabel; score: number }>>([]);
  const [savedFaceCrops, setSavedFaceCrops] = useState<SavedFaceCrop[]>([]);
  const [cropNameInputs, setCropNameInputs] = useState<Record<string, string>>({});

  // Mirror latest settings into refs so running loops read fresh values without teardown
  const settingsRef = useRef({
    confidenceThreshold,
    detectorProfile,
    scaleFactor,
    enableTracking,
    enableEmotions,
    enableIdentification,
    recognitionThreshold,
    knownFaces,
    showKeypoints,
    mirrorWebcam,
    autoLogEnabled,
    feedMode,
    activeScene,
    uploadedLabel,
  });

  useEffect(() => {
    settingsRef.current = {
      confidenceThreshold,
      detectorProfile,
      scaleFactor,
      enableTracking,
      enableEmotions,
      enableIdentification,
      recognitionThreshold,
      knownFaces,
      showKeypoints,
      mirrorWebcam,
      autoLogEnabled,
      feedMode,
      activeScene,
      uploadedLabel,
    };
  }, [
    confidenceThreshold,
    detectorProfile,
    scaleFactor,
    enableTracking,
    enableEmotions,
    enableIdentification,
    recognitionThreshold,
    knownFaces,
    showKeypoints,
    mirrorWebcam,
    autoLogEnabled,
    feedMode,
    activeScene,
    uploadedLabel,
  ]);

  // Enumerate connected webcams safely
  const refreshCameras = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = devices.filter((d) => d.kind === 'videoinput');
      setCameras(videoInputs);
      if (videoInputs.length > 0 && !selectedDeviceId) {
        setSelectedDeviceId(videoInputs[0].deviceId);
      }
    } catch {
      // Ignore permission-restricted device enumeration before getUserMedia
    }
  }, [selectedDeviceId]);

  // Initialize local pretrained BlazeFace neural face detector
  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        await faceDetectorService.initialize({
          minDetectionConfidence: 0.25,
          minSuppressionThreshold: 0.3,
          profile: 'short-range-fast',
        });
        if (mounted) {
          setModelStatus('ready');
          setModelError(null);
        }
      } catch (err) {
        if (mounted) {
          setModelStatus('error');
          setModelError(
            err instanceof Error
              ? err.message
              : 'Unable to initialize pretrained face detection model.'
          );
        }
      }
    })();
    refreshCameras();
    return () => {
      mounted = false;
    };
  }, [refreshCameras]);

  // Update detector profile options dynamically
  useEffect(() => {
    if (modelStatus === 'ready') {
      faceDetectorService.updateOptions({
        profile: detectorProfile,
        minDetectionConfidence: Math.min(0.35, confidenceThreshold),
      });
    }
  }, [detectorProfile, confidenceThreshold, modelStatus]);

  // Draw bounding boxes, corner brackets, identified names, emotion labels, and optional landmarks
  const renderAnnotatedFrame = useCallback(
    (
      sourceCanvas: HTMLCanvasElement,
      detections: TrackedFaceDetection[],
      fpsValue: number,
      opts: {
        showKeypoints: boolean;
        enableTracking: boolean;
        enableEmotions: boolean;
        enableIdentification: boolean;
      }
    ) => {
      const displayCanvas = canvasRef.current;
      if (!displayCanvas) return;
      const w = sourceCanvas.width;
      const h = sourceCanvas.height;
      if (displayCanvas.width !== w || displayCanvas.height !== h) {
        displayCanvas.width = w;
        displayCanvas.height = h;
      }

      const ctx = displayCanvas.getContext('2d');
      if (!ctx) return;

      ctx.drawImage(sourceCanvas, 0, 0, w, h);

      for (const det of detections) {
        const { x1, y1, x2, y2 } = det.bbox;
        const bw = x2 - x1;
        const bh = y2 - y1;
        const isIdentified = opts.enableIdentification && Boolean(det.personName);
        const boxColor = isIdentified ? '#38BDF8' : '#22C55E';

        // Detection box (sky-blue for identified named people, emerald-green for detected faces)
        ctx.strokeStyle = boxColor;
        ctx.lineWidth = 2;
        ctx.strokeRect(x1, y1, bw, bh);

        // Corner brackets
        const corner = Math.max(10, Math.min(24, Math.round(bw * 0.2)));
        ctx.lineWidth = 3.5;
        ctx.beginPath();
        ctx.moveTo(x1, y1 + corner);
        ctx.lineTo(x1, y1);
        ctx.lineTo(x1 + corner, y1);
        ctx.moveTo(x2 - corner, y1);
        ctx.lineTo(x2, y1);
        ctx.lineTo(x2, y1 + corner);
        ctx.moveTo(x1, y2 - corner);
        ctx.lineTo(x1, y2);
        ctx.lineTo(x1 + corner, y2);
        ctx.moveTo(x2 - corner, y2);
        ctx.lineTo(x2, y2);
        ctx.lineTo(x2, y2 - corner);
        ctx.stroke();

        // Label badge above box (identified name or Face #ID + emotion + confidence)
        const idPrefix = isIdentified
          ? det.personName!
          : opts.enableTracking
            ? `Face #${det.trackId}`
            : 'Face';
        const hasEmotion = opts.enableEmotions && Boolean(det.emotion);
        const pct = (
          (hasEmotion ? det.emotionConfidence ?? det.confidence : det.confidence) * 100
        ).toFixed(0);
        const emotionSuffix = hasEmotion ? ` · ${det.emotion}` : '';
        const label = `${idPrefix}${emotionSuffix}  ${pct}%`;
        ctx.font = '600 13px "JetBrains Mono", monospace';
        const metrics = ctx.measureText(label);
        const labelW = Math.ceil(metrics.width) + 14;
        const labelH = 22;
        const labelX = Math.max(4, Math.min(w - labelW - 4, x1));
        const labelY = y1 > labelH + 6 ? y1 - labelH - 4 : y1 + 4;

        ctx.fillStyle = 'rgba(7, 13, 25, 0.92)';
        ctx.fillRect(labelX, labelY, labelW, labelH);
        ctx.strokeStyle = boxColor;
        ctx.lineWidth = 1;
        ctx.strokeRect(labelX, labelY, labelW, labelH);

        ctx.fillStyle = '#F8FAFC';
        ctx.fillText(label, labelX + 7, labelY + 15);

        // Optional facial keypoints
        if (opts.showKeypoints && det.keypoints && det.keypoints.length > 0) {
          ctx.fillStyle = '#38BDF8';
          for (const kp of det.keypoints) {
            ctx.beginPath();
            ctx.arc(kp.x, kp.y, 3.2, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }

      // Compact canvas HUD overlay (top-left)
      const frameSummary = opts.enableEmotions
        ? summarizeFrameEmotions(detections)
        : { dominantEmotion: null };
      const emotionHud = frameSummary.dominantEmotion
        ? `  |  Mood: ${frameSummary.dominantEmotion}`
        : '';
      const hudText = `Faces: ${detections.length}  |  FPS: ${fpsValue.toFixed(1)}${emotionHud}`;
      ctx.font = '600 13px "JetBrains Mono", monospace';
      const hudW = Math.ceil(ctx.measureText(hudText).width) + 20;
      ctx.fillStyle = 'rgba(7, 13, 25, 0.84)';
      ctx.fillRect(14, 14, hudW, 28);
      ctx.strokeStyle = detections.length > 0 ? '#22C55E' : '#334155';
      ctx.lineWidth = 1;
      ctx.strokeRect(14, 14, hudW, 28);
      ctx.fillStyle = '#F8FAFC';
      ctx.fillText(hudText, 24, 32);
    },
    []
  );

  // Shared helper to process a raw canvas frame through BlazeFace + FaceLandmarker + Face ID + IoU tracker
  const processRawCanvasFrame = useCallback(
    (rawCanvas: HTMLCanvasElement, sourceName: string, isVideoFrame = false) => {
      const cfg = settingsRef.current;
      const runResult = faceDetectorService.detectOnImage(
        rawCanvas,
        cfg.confidenceThreshold,
        cfg.enableEmotions,
        {
          isVideoFrame,
          neutralBaseline: neutralBaselineRef.current,
          enableIdentification: cfg.enableIdentification,
          knownFaces: cfg.knownFaces,
          recognitionThreshold: cfg.recognitionThreshold,
        }
      );

      const trackedRaw: TrackedFaceDetection[] = cfg.enableTracking
        ? trackerRef.current.update(runResult.detections)
        : runResult.detections.map((d, idx) => ({ ...d, trackId: idx + 1 }));

      // Apply per-track EMA temporal smoothing on live feeds so blinks and lighting flicker never jitter labels
      const tracked: TrackedFaceDetection[] =
        cfg.enableEmotions && cfg.feedMode !== 'upload'
          ? trackedRaw.map((det) => {
              if (!det.emotion || !det.emotionScores) return det;
              const smoothed = emotionSmootherRef.current.smooth(det.trackId, {
                emotion: det.emotion,
                confidence: det.emotionConfidence ?? 0.6,
                scores: det.emotionScores,
              });
              return {
                ...det,
                emotion: smoothed.emotion,
                emotionConfidence: smoothed.confidence,
                emotionScores: smoothed.scores,
              };
            })
          : trackedRaw;

      const fps = fpsMonitorRef.current.tick(performance.now());
      const { avgConfidence: avgC, maxConfidence: maxC } = computeConfidenceStats(tracked);
      const emotionSummary = cfg.enableEmotions
        ? summarizeFrameEmotions(tracked)
        : { dominantEmotion: null };

      // Compute full 12-emotion average distribution sorted from strongest to weakest
      let allExpressions: Array<{ label: EmotionLabel; score: number }> = [];
      if (cfg.enableEmotions) {
        const withScores = tracked.filter((d) => Boolean(d.emotionScores));
        if (withScores.length > 0) {
          allExpressions = ALL_EMOTIONS.map((label) => {
            const total = withScores.reduce(
              (acc, d) => acc + (d.emotionScores?.[label] ?? 0),
              0
            );
            return { label, score: total / withScores.length };
          }).sort((a, b) => b.score - a.score);
        }
      }

      const identifiedNames = Array.from(
        new Set(tracked.map((d) => d.personName).filter((n): n is string => Boolean(n)))
      );

      currentDetectionsRef.current = tracked;
      renderAnnotatedFrame(rawCanvas, tracked, fps, {
        showKeypoints: cfg.showKeypoints,
        enableTracking: cfg.enableTracking,
        enableEmotions: cfg.enableEmotions,
        enableIdentification: cfg.enableIdentification,
      });

      setFaceCount(tracked.length);
      setAvgConfidence(avgC);
      setMaxConfidence(maxC);
      setLiveFps(fps);
      setInferenceMs(runResult.inferenceMs);
      setPeakFaces((prev) => Math.max(prev, tracked.length));
      setDominantEmotion(emotionSummary.dominantEmotion);
      setEmotionAverages(allExpressions);

      const now = Date.now();
      if (
        cfg.autoLogEnabled &&
        tracked.length > 0 &&
        (now - lastAutoLogRef.current >= 8000 ||
          (lastLoggedFaceCountRef.current !== tracked.length &&
            now - lastAutoLogRef.current >= 2500))
      ) {
        lastAutoLogRef.current = now;
        lastLoggedFaceCountRef.current = tracked.length;
        onLogHistory({
          id: `log-${now}-${Math.random().toString(36).slice(2, 6)}`,
          timestamp: formatTimestamp(new Date(now)),
          eventType: 'live_log',
          sourceLabel: sourceName,
          faceCount: tracked.length,
          dominantEmotion: emotionSummary.dominantEmotion ?? '',
          identifiedNames,
          avgConfidence: avgC,
          maxConfidence: maxC,
          modelName: runResult.engineLabel,
          fps,
        });
      }
    },
    [onLogHistory, renderAnnotatedFrame]
  );

  // Stop all active loops and camera tracks cleanly
  const stopActiveFeed = useCallback((nextMode: FeedMode = 'idle') => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (sceneTimerRef.current !== null) {
      window.clearInterval(sceneTimerRef.current);
      sceneTimerRef.current = null;
    }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    lastVideoTimeRef.current = -1;
    trackerRef.current.reset();
    emotionSmootherRef.current.reset();
    fpsMonitorRef.current.reset();

    if (nextMode === 'idle') {
      currentDetectionsRef.current = [];
      setFaceCount(0);
      setAvgConfidence(0);
      setMaxConfidence(0);
      setLiveFps(0);
      setInferenceMs(0);
      setDominantEmotion(null);
      setEmotionAverages([]);
    }
    setFeedMode(nextMode);
  }, []);

  // Load & run a static or test scene image through the real neural face detector
  const loadImageAndRun = useCallback(
    (imageUrl: string, label: string, mode: 'scene' | 'upload') => {
      stopActiveFeed(mode);
      setCameraError(null);
      setPeakFaces(0);
      phaseRef.current = 0;

      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        sceneImageRef.current = img;

        const runTick = () => {
          const loadedImg = sceneImageRef.current;
          if (!loadedImg || !faceDetectorService.isReady) return;

          if (!rawCanvasRef.current) {
            rawCanvasRef.current = document.createElement('canvas');
          }
          const rawCanvas = rawCanvasRef.current;
          const targetW = 960;
          const targetH = 540;
          if (rawCanvas.width !== targetW || rawCanvas.height !== targetH) {
            rawCanvas.width = targetW;
            rawCanvas.height = targetH;
          }

          const ctx = rawCanvas.getContext('2d');
          if (!ctx) return;

          // Subtle 4px horizontal camera sway in test-scene mode so live FPS & IoU tracking stay active
          phaseRef.current += 0.35;
          const swayX = mode === 'scene' ? Math.sin(phaseRef.current) * 4 : 0;
          const swayY = mode === 'scene' ? Math.cos(phaseRef.current * 0.7) * 2 : 0;

          // Cover-fit image cleanly into 16:9 canvas
          const scale = Math.max((targetW + 16) / loadedImg.naturalWidth, (targetH + 16) / loadedImg.naturalHeight);
          const drawW = loadedImg.naturalWidth * scale;
          const drawH = loadedImg.naturalHeight * scale;
          const dx = (targetW - drawW) / 2 + swayX;
          const dy = (targetH - drawH) / 2 + swayY;

          ctx.fillStyle = '#050912';
          ctx.fillRect(0, 0, targetW, targetH);
          ctx.drawImage(loadedImg, dx, dy, drawW, drawH);

          processRawCanvasFrame(rawCanvas, label, false);
        };

        // Run first inference immediately
        runTick();

        // Keep test scene gently ticking at ~4.5 FPS (220ms) for live tracking without hogging CPU
        if (mode === 'scene') {
          sceneTimerRef.current = window.setInterval(runTick, 220);
        }
      };
      img.onerror = () => {
        setCameraError(`Unable to load image source "${label}".`);
      };
      img.src = imageUrl;
    },
    [processRawCanvasFrame, stopActiveFeed]
  );

  // Automatically start the initial test scene once the neural model is ready
  const hasAutoStartedRef = useRef(false);
  useEffect(() => {
    if (modelStatus === 'ready' && !hasAutoStartedRef.current) {
      hasAutoStartedRef.current = true;
      loadImageAndRun(activeScene.imageUrl, activeScene.label, 'scene');
    }
  }, [modelStatus, activeScene, loadImageAndRun]);

  // Re-run uploaded single photo immediately when settings change
  useEffect(() => {
    if (feedMode === 'upload' && modelStatus === 'ready' && rawCanvasRef.current) {
      processRawCanvasFrame(rawCanvasRef.current, uploadedLabel || 'Uploaded Photo', false);
    }
  }, [
    confidenceThreshold,
    showKeypoints,
    enableTracking,
    enableEmotions,
    enableIdentification,
    recognitionThreshold,
    knownFaces,
    detectorProfile,
    feedMode,
    modelStatus,
    uploadedLabel,
    processRawCanvasFrame,
  ]);

  // Clean up on unmount
  useEffect(() => {
    return () => {
      stopActiveFeed('idle');
    };
  }, [stopActiveFeed]);

  // Start real live webcam capture
  const handleStartCamera = async (overrideDeviceId?: string) => {
    setCameraError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError(
        'This browser does not support webcam capture (MediaDevices API unavailable). Use a Test Scene or Upload Photo instead.'
      );
      return;
    }

    stopActiveFeed('webcam');
    setPeakFaces(0);

    const targetDevice = overrideDeviceId ?? selectedDeviceId;
    const constraints: MediaStreamConstraints = {
      video: targetDevice
        ? {
            deviceId: { exact: targetDevice },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          }
        : {
            width: { ideal: 1280 },
            height: { ideal: 720 },
            facingMode: 'user',
          },
      audio: false,
    };

    try {
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      streamRef.current = stream;
      await refreshCameras();

      const video = videoRef.current;
      if (!video) return;
      video.srcObject = stream;
      await video.play();

      const activeTrack = stream.getVideoTracks()[0];
      const cameraLabel = activeTrack?.label ? `Webcam (${activeTrack.label})` : 'Live Webcam';

      onNotify(`Connected to ${cameraLabel}.`);

      const pumpWebcam = () => {
        if (!streamRef.current || !videoRef.current) return;
        const vid = videoRef.current;

        if (vid.readyState >= 2 && vid.currentTime !== lastVideoTimeRef.current) {
          lastVideoTimeRef.current = vid.currentTime;
          const scale = settingsRef.current.scaleFactor;
          const targetW = Math.max(320, Math.round((vid.videoWidth || 960) * scale));
          const targetH = Math.max(180, Math.round((vid.videoHeight || 540) * scale));

          if (!rawCanvasRef.current) {
            rawCanvasRef.current = document.createElement('canvas');
          }
          const rawCanvas = rawCanvasRef.current;
          if (rawCanvas.width !== targetW || rawCanvas.height !== targetH) {
            rawCanvas.width = targetW;
            rawCanvas.height = targetH;
          }

          const ctx = rawCanvas.getContext('2d');
          if (ctx) {
            ctx.save();
            if (settingsRef.current.mirrorWebcam) {
              ctx.translate(targetW, 0);
              ctx.scale(-1, 1);
            }
            ctx.drawImage(vid, 0, 0, targetW, targetH);
            ctx.restore();
            processRawCanvasFrame(rawCanvas, cameraLabel, true);
          }
        }

        rafRef.current = requestAnimationFrame(pumpWebcam);
      };

      rafRef.current = requestAnimationFrame(pumpWebcam);
    } catch (err) {
      stopActiveFeed('idle');
      const domErr = err as DOMException;
      if (domErr?.name === 'NotAllowedError' || domErr?.name === 'PermissionDeniedError') {
        setCameraError(
          'Webcam permission was denied. Allow camera access in your browser address bar, or run a Test Scene below.'
        );
      } else if (domErr?.name === 'NotFoundError' || domErr?.name === 'DevicesNotFoundError') {
        setCameraError(
          'No webcam hardware was detected on this device. Connect a camera or test multi-face detection with a Test Scene.'
        );
      } else if (domErr?.name === 'NotReadableError') {
        setCameraError(
          'Your webcam is currently busy in another application (such as Zoom or Teams). Close it and click Start Camera again.'
        );
      } else {
        setCameraError(
          domErr?.message || 'Unable to access webcam. Verify camera permissions or use a Test Scene.'
        );
      }
    }
  };

  const handleStopFeed = () => {
    stopActiveFeed('idle');
    setCameraError(null);
    onNotify('Video feed stopped.');
  };

  const handleSelectScene = (scene: TestScene) => {
    setActiveScene(scene);
    loadImageAndRun(scene.imageUrl, scene.label, 'scene');
    onNotify(`Loaded test scene: ${scene.label}.`);
  };

  const handleCalibrateNeutral = () => {
    const withRaw = currentDetectionsRef.current.filter((d) => Boolean(d.rawBlendshapes));
    if (withRaw.length === 0) {
      onNotify('Look at the camera with a relaxed face so a neutral baseline can be captured.');
      return;
    }
    const avgBaseline: BlendshapeMap = {};
    const keys = Object.keys(withRaw[0].rawBlendshapes ?? {});
    for (const key of keys) {
      let sum = 0;
      for (const det of withRaw) {
        sum += det.rawBlendshapes?.[key] ?? 0;
      }
      avgBaseline[key] = sum / withRaw.length;
    }
    neutralBaselineRef.current = avgBaseline;
    emotionSmootherRef.current.reset();
    setIsNeutralCalibrated(true);
    if (feedMode === 'upload' && rawCanvasRef.current) {
      processRawCanvasFrame(rawCanvasRef.current, uploadedLabel || 'Uploaded Photo', false);
    }
    onNotify('Calibrated resting neutral expression baseline.');
  };

  const handleResetCalibration = () => {
    neutralBaselineRef.current = null;
    emotionSmootherRef.current.reset();
    setIsNeutralCalibrated(false);
    if (feedMode === 'upload' && rawCanvasRef.current) {
      processRawCanvasFrame(rawCanvasRef.current, uploadedLabel || 'Uploaded Photo', false);
    }
    onNotify('Neutral expression baseline cleared.');
  };

  const handlePhotoUpload = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        const label = `Photo (${file.name})`;
        setUploadedLabel(label);
        loadImageAndRun(reader.result, label, 'upload');
        onNotify(`Running face detection on ${file.name}.`);
      }
    };
    reader.readAsDataURL(file);
    e.target.value = '';
  };

  const getCurrentSourceLabel = () => {
    if (feedMode === 'webcam') return 'Live Webcam';
    if (feedMode === 'upload') return uploadedLabel || 'Uploaded Photo';
    return activeScene.label;
  };

  const handleCaptureScreenshot = () => {
    const canvas = canvasRef.current;
    if (!canvas || feedMode === 'idle') return;

    const dataUrl = canvas.toDataURL('image/png');
    const now = new Date();
    const filename = `screenshot_${now.toISOString().replace(/[:.]/g, '-').slice(0, 19)}.png`;

    const identifiedNames = Array.from(
      new Set(
        currentDetectionsRef.current
          .map((d) => d.personName)
          .filter((n): n is string => Boolean(n))
      )
    );

    onLogHistory({
      id: `shot-${now.getTime()}`,
      timestamp: formatTimestamp(now),
      eventType: 'screenshot',
      sourceLabel: getCurrentSourceLabel(),
      faceCount,
      dominantEmotion: dominantEmotion ?? '',
      identifiedNames,
      avgConfidence,
      maxConfidence,
      modelName: faceDetectorService.getModelDisplayName(
        detectorProfile,
        enableEmotions,
        enableIdentification && knownFaces.length > 0
      ),
      fps: liveFps,
      screenshotDataUrl: dataUrl,
      screenshotFilename: filename,
    });

    const link = document.createElement('a');
    link.href = dataUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);

    onNotify(`Captured screenshot (${faceCount} face${faceCount === 1 ? '' : 's'}) and logged to history.`);
  };

  const handleSaveDetectedFaces = () => {
    const rawCanvas = rawCanvasRef.current;
    const dets = currentDetectionsRef.current;
    if (!rawCanvas || dets.length === 0) {
      onNotify('No faces currently detected in the frame to crop and save.');
      return;
    }

    const crops: SavedFaceCrop[] = [];
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);

    dets.forEach((det, idx) => {
      const { x1, y1, x2, y2 } = det.bbox;
      const bw = x2 - x1;
      const bh = y2 - y1;
      const padX = Math.round(bw * 0.14);
      const padY = Math.round(bh * 0.16);
      const cx1 = Math.max(0, x1 - padX);
      const cy1 = Math.max(0, y1 - padY);
      const cx2 = Math.min(rawCanvas.width, x2 + padX);
      const cy2 = Math.min(rawCanvas.height, y2 + padY);
      const cw = cx2 - cx1;
      const ch = cy2 - cy1;
      if (cw <= 0 || ch <= 0) return;

      const cropCanvas = document.createElement('canvas');
      cropCanvas.width = cw;
      cropCanvas.height = ch;
      const ctx = cropCanvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(rawCanvas, cx1, cy1, cw, ch, 0, 0, cw, ch);

      const emotionSlug = det.emotion ? `_${det.emotion.toLowerCase()}` : '';
      const nameSlug = det.personName
        ? `_${det.personName.toLowerCase().replace(/[^a-z0-9]+/g, '_')}`
        : '';
      crops.push({
        id: `crop-${stamp}-${idx}`,
        trackId: det.trackId,
        confidence: det.confidence,
        emotion: det.emotion,
        emotionConfidence: det.emotionConfidence,
        personName: det.personName,
        faceDescriptor: det.faceDescriptor,
        dataUrl: cropCanvas.toDataURL('image/png'),
        filename: `face_${stamp}_id${det.trackId}${nameSlug}${emotionSlug}.png`,
      });
    });

    setSavedFaceCrops((prev) => [...crops, ...prev].slice(0, 12));

    const identifiedNames = Array.from(
      new Set(dets.map((d) => d.personName).filter((n): n is string => Boolean(n)))
    );

    const now = new Date();
    onLogHistory({
      id: `faces-${now.getTime()}`,
      timestamp: formatTimestamp(now),
      eventType: 'saved_faces',
      sourceLabel: getCurrentSourceLabel(),
      faceCount: crops.length,
      dominantEmotion: dominantEmotion ?? '',
      identifiedNames,
      avgConfidence,
      maxConfidence,
      modelName: faceDetectorService.getModelDisplayName(
        detectorProfile,
        enableEmotions,
        enableIdentification && knownFaces.length > 0
      ),
      fps: liveFps,
      screenshotFilename: `${crops.length} cropped face(s)`,
    });

    onNotify(`Extracted ${crops.length} cropped face image(s) below — you can name and enroll any face.`);
  };

  const handleQuickEnrollCrop = (crop: SavedFaceCrop) => {
    const typedName = (cropNameInputs[crop.id] ?? '').trim();
    if (!typedName) {
      onNotify('Enter a name for this face before enrolling.');
      return;
    }
    if (!crop.faceDescriptor || crop.faceDescriptor.length === 0) {
      onNotify('No face descriptor available for this crop. Try enrolling via the Known Faces tab.');
      return;
    }
    onAddKnownFace({
      id: `known-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: typedName,
      thumbnailDataUrl: crop.dataUrl,
      descriptor: crop.faceDescriptor,
      addedAt: formatTimestamp(new Date()),
      sourceLabel: getCurrentSourceLabel(),
    });
    setCropNameInputs((prev) => ({ ...prev, [crop.id]: '' }));
    onNotify(`Enrolled "${typedName}" — now identifying automatically in live frames.`);
  };

  const handleQuickExportCsv = () => {
    if (history.length === 0) return;
    const csv = serializeHistoryToCsv(history);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `face_detection_history_${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    onNotify(`Exported ${history.length} detection record(s) to CSV.`);
  };

  const isRunning = feedMode !== 'idle';
  const statusText =
    cameraError
      ? 'Camera Error'
      : feedMode === 'webcam'
        ? 'Live Webcam'
        : feedMode === 'scene'
          ? `Test Stream · ${activeScene.shortLabel}`
          : feedMode === 'upload'
            ? 'Photo Analysis'
            : 'Standby';

  const recentHistory = history.slice(0, 6);

  return (
    <div className="space-y-6">
      {/* Main 2-Column Dashboard Grid: Video Preview Center + Statistics/Controls Right */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-start">
        {/* Left/Center: Live Video Preview & Controls */}
        <div className="lg:col-span-8 space-y-5">
          <div className="rounded-xl border border-[#1E2D4A] bg-[#0E1729] overflow-hidden">
            {/* Viewport Top Strip */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1E2D4A] px-5 py-3.5">
              <div className="flex items-center gap-3 min-w-0">
                <h1 className="text-base font-semibold text-slate-100 whitespace-nowrap">
                  Live Face Detection Viewport
                </h1>
                <span className="text-slate-600" aria-hidden="true">·</span>
                <span className="text-xs text-slate-400 truncate">
                  {modelStatus === 'loading'
                    ? 'Loading BlazeFace & 12-Emotion weights...'
                    : modelStatus === 'error'
                      ? 'Model failed to load'
                      : `${faceDetectorService.getModelDisplayName(
                          detectorProfile,
                          enableEmotions,
                          enableIdentification && knownFaces.length > 0
                        )} · ${inferenceMs.toFixed(0)}ms`}
                </span>
              </div>

              <div className="flex items-center gap-2 text-xs font-medium shrink-0">
                {isRunning && !cameraError && (
                  <span
                    aria-hidden="true"
                    className="h-2 w-2 rounded-full bg-emerald-500"
                  />
                )}
                <span
                  data-testid="camera-status-text"
                  className={
                    cameraError
                      ? 'text-red-400'
                      : isRunning
                        ? 'text-emerald-400'
                        : 'text-slate-400'
                  }
                >
                  {statusText}
                </span>
              </div>
            </div>

            {/* 16:9 Live Video Canvas */}
            <div className="relative aspect-video w-full bg-[#050912]">
              <video
                ref={videoRef}
                playsInline
                muted
                className="hidden"
                aria-hidden="true"
              />
              <canvas
                ref={canvasRef}
                data-testid="detection-canvas"
                data-faces={faceCount}
                data-mode={feedMode}
                className={`h-full w-full object-contain ${feedMode === 'idle' ? 'hidden' : 'block'}`}
              />

              {/* Standby / Error / Loading Overlay */}
              {(feedMode === 'idle' || modelStatus === 'loading' || cameraError || modelError) && (
                <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#050912]/90 px-6 text-center">
                  {cameraError || modelError ? (
                    <div className="max-w-md space-y-3">
                      <AlertCircle className="mx-auto h-8 w-8 text-red-400" aria-hidden="true" />
                      <h2 className="text-base font-semibold text-slate-100">
                        {cameraError ? 'Webcam Unavailable' : 'Model Initialization Error'}
                      </h2>
                      <p className="text-sm text-slate-300 leading-relaxed">
                        {cameraError || modelError}
                      </p>
                      <div className="flex flex-wrap items-center justify-center gap-2.5 pt-2">
                        <button
                          type="button"
                          onClick={() => handleStartCamera()}
                          className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-500 transition-colors"
                        >
                          Retry Webcam
                        </button>
                        <button
                          type="button"
                          onClick={() => handleSelectScene(TEST_SCENES[0])}
                          className="rounded-lg border border-[#1E2D4A] bg-[#0E1729] px-4 py-2 text-xs font-medium text-slate-200 hover:bg-[#16233D] transition-colors"
                        >
                          Run Multi-Face Test Scene
                        </button>
                      </div>
                    </div>
                  ) : modelStatus === 'loading' ? (
                    <div className="space-y-2">
                      <RefreshCw
                        className="mx-auto h-6 w-6 animate-spin text-blue-400"
                        aria-hidden="true"
                      />
                      <p className="text-sm font-medium text-slate-200">
                        Loading pretrained BlazeFace neural face detector...
                      </p>
                      <p className="text-xs text-slate-400">
                        100% local processing — face detection, 12 emotions &amp; named Face ID.
                      </p>
                    </div>
                  ) : (
                    <div className="max-w-md space-y-3">
                      <Camera className="mx-auto h-8 w-8 text-slate-500" aria-hidden="true" />
                      <h2 className="text-base font-semibold text-slate-100">Camera Standby</h2>
                      <p className="text-sm text-slate-400">
                        Click Start Camera to stream live webcam video, or choose a multi-face test scene below.
                      </p>
                      <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1">
                        <button
                          type="button"
                          onClick={() => handleStartCamera()}
                          className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-500 transition-colors"
                        >
                          Start Camera
                        </button>
                        <button
                          type="button"
                          onClick={() => handleSelectScene(activeScene)}
                          className="rounded-lg border border-[#1E2D4A] bg-[#0E1729] px-4 py-2 text-xs font-medium text-slate-200 hover:bg-[#16233D] transition-colors"
                        >
                          Resume Test Scene
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Primary Action Buttons Toolbar */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#1E2D4A] px-5 py-4">
              <div className="flex flex-wrap items-center gap-2.5">
                <button
                  type="button"
                  onClick={() => handleStartCamera()}
                  disabled={modelStatus !== 'ready'}
                  className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white whitespace-nowrap shrink-0 transition-colors hover:bg-blue-500 disabled:opacity-50"
                >
                  <Camera className="h-4 w-4" aria-hidden="true" />
                  <span>{feedMode === 'webcam' ? 'Restart Camera' : 'Start Camera'}</span>
                </button>

                <button
                  type="button"
                  onClick={handleStopFeed}
                  disabled={!isRunning}
                  className="inline-flex items-center gap-2 rounded-lg bg-red-600/90 px-4 py-2 text-sm font-semibold text-white whitespace-nowrap shrink-0 transition-colors hover:bg-red-500 disabled:opacity-40"
                >
                  <CameraOff className="h-4 w-4" aria-hidden="true" />
                  <span>{feedMode === 'webcam' ? 'Stop Camera' : 'Stop Feed'}</span>
                </button>

                <button
                  type="button"
                  onClick={handleCaptureScreenshot}
                  disabled={!isRunning}
                  className="inline-flex items-center gap-2 rounded-lg bg-blue-600/15 border border-blue-500/40 px-4 py-2 text-sm font-medium text-blue-300 whitespace-nowrap shrink-0 transition-colors hover:bg-blue-600/25 disabled:opacity-40"
                >
                  <ImagePlus className="h-4 w-4" aria-hidden="true" />
                  <span>Capture Screenshot</span>
                </button>

                <button
                  type="button"
                  onClick={handleSaveDetectedFaces}
                  disabled={!isRunning || faceCount === 0}
                  className="inline-flex items-center gap-2 rounded-lg bg-emerald-600/20 border border-emerald-500/40 px-4 py-2 text-sm font-medium text-emerald-300 whitespace-nowrap shrink-0 transition-colors hover:bg-emerald-600/30 disabled:opacity-40"
                >
                  <Scissors className="h-4 w-4" aria-hidden="true" />
                  <span>Save Detected Faces</span>
                </button>
              </div>

              <div>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  onChange={handlePhotoUpload}
                  className="hidden"
                  aria-label="Upload photo for face detection"
                />
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={modelStatus !== 'ready'}
                  className="inline-flex items-center gap-2 rounded-lg border border-[#1E2D4A] bg-[#09101F] px-3.5 py-2 text-xs font-medium text-slate-200 whitespace-nowrap shrink-0 transition-colors hover:bg-[#16233D] disabled:opacity-50"
                >
                  <Upload className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Upload Photo</span>
                </button>
              </div>
            </div>

            {/* Interactive Test Scenes Selector Bar */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#1E2D4A] bg-[#0A1221] px-5 py-3">
              <span className="text-xs font-medium text-slate-400">
                Sample Multi-Face Feeds (No Webcam Required):
              </span>
              <div className="flex flex-wrap items-center gap-1.5">
                {TEST_SCENES.map((scene) => {
                  const active = feedMode === 'scene' && activeScene.id === scene.id;
                  return (
                    <button
                      key={scene.id}
                      type="button"
                      onClick={() => handleSelectScene(scene)}
                      disabled={modelStatus !== 'ready'}
                      className={`rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition-colors ${
                        active
                          ? 'bg-blue-600 text-white'
                          : 'bg-[#0E1729] text-slate-300 border border-[#1E2D4A] hover:bg-[#16233D] hover:text-white'
                      }`}
                    >
                      {scene.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Extracted Face Crops Strip (appears when Save Detected Faces is clicked) */}
          {savedFaceCrops.length > 0 && (
            <div
              data-testid="saved-faces-strip"
              className="rounded-xl border border-[#1E2D4A] bg-[#0E1729] p-5 space-y-3"
            >
              <div className="flex items-center justify-between gap-4">
                <div>
                  <h2 className="text-sm font-semibold text-slate-100">
                    Saved Detected Face Crops ({savedFaceCrops.length})
                  </h2>
                  <p className="text-xs text-slate-400">
                    Cropped directly from clean unannotated frames — click any face to download PNG.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setSavedFaceCrops([])}
                  className="text-xs font-medium text-slate-400 hover:text-slate-200"
                >
                  Clear Strip
                </button>
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4">
                {savedFaceCrops.map((crop) => (
                  <div
                    key={crop.id}
                    className="group overflow-hidden rounded-lg border border-[#1E2D4A] bg-[#070D19] flex flex-col"
                  >
                    <img
                      src={crop.dataUrl}
                      alt={crop.personName || `Detected Face #${crop.trackId}`}
                      referrerPolicy="no-referrer"
                      className="aspect-square w-full object-cover"
                    />
                    <div className="p-2.5 space-y-2 text-xs">
                      <div className="flex items-center justify-between gap-1">
                        <div className="min-w-0">
                          <div className="font-mono tabular-nums text-emerald-400 truncate">
                            {crop.personName ? crop.personName : `#${crop.trackId}`} ·{' '}
                            {(crop.confidence * 100).toFixed(0)}%
                          </div>
                          {crop.emotion && (
                            <div className="text-[11px] font-medium text-sky-300 truncate">
                              {crop.emotion}
                            </div>
                          )}
                        </div>
                        <a
                          href={crop.dataUrl}
                          download={crop.filename}
                          aria-label={`Download Face #${crop.trackId}`}
                          className="text-slate-400 hover:text-white shrink-0"
                        >
                          <Download className="h-3.5 w-3.5" aria-hidden="true" />
                        </a>
                      </div>

                      {crop.faceDescriptor && crop.faceDescriptor.length > 0 && (
                        <form
                          onSubmit={(e) => {
                            e.preventDefault();
                            handleQuickEnrollCrop(crop);
                          }}
                          className="flex items-center gap-1 pt-1 border-t border-[#1E2D4A]/70"
                        >
                          <input
                            type="text"
                            value={cropNameInputs[crop.id] ?? ''}
                            onChange={(e) =>
                              setCropNameInputs((prev) => ({
                                ...prev,
                                [crop.id]: e.target.value,
                              }))
                            }
                            placeholder="Name person..."
                            aria-label={`Assign name to Face #${crop.trackId}`}
                            className="min-w-0 flex-1 rounded border border-[#1E2D4A] bg-[#09101F] px-2 py-1 text-[11px] text-slate-100 placeholder:text-slate-500 focus:border-blue-500 focus:outline-none"
                          />
                          <button
                            type="submit"
                            className="rounded bg-blue-600 px-2 py-1 text-[11px] font-semibold text-white hover:bg-blue-500 shrink-0"
                          >
                            Save
                          </button>
                        </form>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Right Column: Live Statistics & Model Settings Panel */}
        <aside
          aria-label="Statistics and detection settings"
          className="lg:col-span-4 rounded-xl border border-[#1E2D4A] bg-[#0E1729] divide-y divide-[#1E2D4A]"
        >
          {/* Telemetry Grid (Clean hairlines, zero nested card clutter) */}
          <div className="p-5 space-y-4">
            <h2 className="text-sm font-semibold text-slate-100">Detection Statistics</h2>
            <div className="grid grid-cols-2 gap-x-6 gap-y-4">
              <div>
                <p className="text-xs text-slate-400">Total Faces</p>
                <p
                  data-testid="metric-total-faces"
                  className="mt-0.5 font-mono text-3xl font-semibold tabular-nums text-emerald-400"
                >
                  {faceCount}
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-400">Avg Confidence</p>
                <p
                  data-testid="metric-avg-confidence"
                  className="mt-0.5 font-mono text-3xl font-semibold tabular-nums text-emerald-400"
                >
                  {(avgConfidence * 100).toFixed(1)}%
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-400">Dominant Emotion</p>
                <p
                  data-testid="metric-dominant-emotion"
                  className="mt-0.5 text-xl font-semibold text-sky-300 truncate"
                >
                  {enableEmotions ? dominantEmotion ?? '—' : 'Off'}
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-400">Live FPS · Peak</p>
                <p
                  data-testid="metric-fps"
                  className="mt-0.5 font-mono text-xl font-semibold tabular-nums text-slate-100"
                >
                  {liveFps.toFixed(1)} <span className="text-slate-600 font-normal">·</span>{' '}
                  <span data-testid="metric-peak-faces" className="text-slate-300">
                    {peakFaces}
                  </span>
                </p>
              </div>
            </div>

            {/* Live Expression Breakdown Bars (Top 8 by default, expandable to all 12 emotions) */}
            {enableEmotions && emotionAverages.length > 0 && (
              <div
                data-testid="emotion-breakdown"
                className="pt-3 border-t border-[#1E2D4A]/70 space-y-2"
              >
                <div className="flex items-center justify-between text-xs gap-2">
                  <span className="font-medium text-slate-300">
                    Expression Profile ({ALL_EMOTIONS.length})
                  </span>
                  <div className="flex items-center gap-2.5 shrink-0">
                    <button
                      type="button"
                      onClick={() => setShowAllEmotions((prev) => !prev)}
                      className="text-[11px] font-medium text-slate-400 hover:text-slate-200 transition-colors"
                    >
                      {showAllEmotions ? 'Top 8' : 'All 12'}
                    </button>
                    {isNeutralCalibrated ? (
                      <button
                        type="button"
                        onClick={handleResetCalibration}
                        className="text-[11px] font-medium text-sky-400 hover:text-sky-300 transition-colors"
                      >
                        Reset Neutral
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={handleCalibrateNeutral}
                        className="text-[11px] font-medium text-blue-400 hover:text-blue-300 transition-colors"
                      >
                        Calibrate Neutral
                      </button>
                    )}
                  </div>
                </div>
                <div className="space-y-1.5">
                  {emotionAverages.slice(0, showAllEmotions ? 12 : 8).map((item) => {
                    const pct = Math.round(item.score * 100);
                    return (
                      <div key={item.label} className="space-y-0.5">
                        <div className="flex items-center justify-between text-xs">
                          <span className="text-slate-300">{item.label}</span>
                          <span className="font-mono text-[11px] tabular-nums text-slate-400">
                            {pct}%
                          </span>
                        </div>
                        <div className="h-1.5 w-full rounded-full bg-[#09101F] overflow-hidden">
                          <div
                            className={`h-full rounded-full transition-all duration-150 ${getBarWidthClass(
                              item.score
                            )} ${getEmotionBarClass(item.label)}`}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* Camera & AI Model Settings */}
          <div className="p-5 space-y-4">
            <h2 className="text-sm font-semibold text-slate-100">Model & Camera Settings</h2>

            {/* Camera Device Select */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <label htmlFor="camera-device-select" className="text-xs font-medium text-slate-300">
                  Camera Device
                </label>
                <button
                  type="button"
                  onClick={refreshCameras}
                  className="text-xs text-blue-400 hover:text-blue-300"
                >
                  Refresh
                </button>
              </div>
              <select
                id="camera-device-select"
                value={selectedDeviceId}
                onChange={(e) => {
                  setSelectedDeviceId(e.target.value);
                  if (feedMode === 'webcam') {
                    handleStartCamera(e.target.value);
                  }
                }}
                className="w-full rounded-lg border border-[#1E2D4A] bg-[#09101F] px-3 py-2 text-xs text-slate-100 focus:border-blue-500 focus:outline-none"
              >
                {cameras.length === 0 ? (
                  <option value="">Default System Webcam</option>
                ) : (
                  cameras.map((cam, idx) => (
                    <option key={cam.deviceId || idx} value={cam.deviceId}>
                      {cam.label || `Camera #${idx + 1}`}
                    </option>
                  ))
                )}
              </select>
            </div>

            {/* Detection Profile */}
            <div className="space-y-1.5">
              <label htmlFor="model-profile-select" className="text-xs font-medium text-slate-300">
                Pretrained Face Model Mode
              </label>
              <select
                id="model-profile-select"
                value={detectorProfile}
                onChange={(e) => setDetectorProfile(e.target.value as DetectorProfile)}
                className="w-full rounded-lg border border-[#1E2D4A] bg-[#09101F] px-3 py-2 text-xs text-slate-100 focus:border-blue-500 focus:outline-none"
              >
                <option value="short-range-fast">BlazeFace Neural (Short-Range Fast)</option>
                <option value="high-recall">BlazeFace Neural (High Recall Multi-Angle)</option>
              </select>
            </div>

            {/* Confidence Threshold Slider */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="confidence-slider" className="font-medium text-slate-300">
                  Confidence Threshold
                </label>
                <span className="font-mono font-semibold tabular-nums text-emerald-400">
                  {Math.round(confidenceThreshold * 100)}%
                </span>
              </div>
              <input
                id="confidence-slider"
                type="range"
                min={0.2}
                max={0.95}
                step={0.05}
                value={confidenceThreshold}
                onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                className="w-full accent-blue-500 cursor-pointer"
              />
              <div className="flex justify-between font-mono text-[11px] text-slate-500 tabular-nums">
                <span>20%</span>
                <span>55%</span>
                <span>95%</span>
              </div>
            </div>

            {/* Inference Scale */}
            <div className="space-y-1.5">
              <label htmlFor="scale-factor-select" className="text-xs font-medium text-slate-300">
                Webcam Inference Resolution
              </label>
              <select
                id="scale-factor-select"
                value={scaleFactor}
                onChange={(e) => setScaleFactor(Number(e.target.value))}
                className="w-full rounded-lg border border-[#1E2D4A] bg-[#09101F] px-3 py-2 text-xs text-slate-100 focus:border-blue-500 focus:outline-none"
              >
                <option value={1.0}>100% Native (Highest Accuracy)</option>
                <option value={0.75}>75% Balanced (Recommended)</option>
                <option value={0.5}>50% Fast (Maximum FPS)</option>
              </select>
            </div>

            {/* Known Faces Quick Access */}
            <div className="flex items-center justify-between gap-2 rounded-lg border border-[#1E2D4A] bg-[#09101F] px-3 py-2">
              <div className="min-w-0">
                <p className="text-xs font-medium text-slate-200">
                  Known Faces ({knownFaces.length})
                </p>
                <p className="text-[11px] text-slate-500 truncate">
                  {knownFaces.length > 0
                    ? 'Matching live faces against enrolled photos'
                    : 'Add named photos to identify people'}
                </p>
              </div>
              <button
                type="button"
                onClick={onOpenKnownFaces}
                className="inline-flex items-center gap-1.5 rounded-md bg-blue-600/20 border border-blue-500/40 px-2.5 py-1.5 text-xs font-medium text-blue-300 hover:bg-blue-600/30 whitespace-nowrap shrink-0 transition-colors"
              >
                <UserPlus className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Add / Manage</span>
              </button>
            </div>

            {knownFaces.length > 0 && enableIdentification && (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor="recognition-slider" className="font-medium text-slate-300">
                    Face Match Threshold
                  </label>
                  <span className="font-mono font-semibold tabular-nums text-sky-400">
                    {Math.round(recognitionThreshold * 100)}%
                  </span>
                </div>
                <input
                  id="recognition-slider"
                  type="range"
                  min={0.45}
                  max={0.85}
                  step={0.02}
                  value={recognitionThreshold}
                  onChange={(e) => setRecognitionThreshold(Number(e.target.value))}
                  className="w-full accent-sky-400 cursor-pointer"
                />
              </div>
            )}

            {/* Toggles */}
            <div className="grid grid-cols-2 gap-3 pt-1">
              <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={enableTracking}
                  onChange={(e) => {
                    setEnableTracking(e.target.checked);
                    if (!e.target.checked) trackerRef.current.reset();
                  }}
                  className="h-4 w-4 rounded border-[#1E2D4A] bg-[#09101F] accent-emerald-500"
                />
                <span>Face Tracking</span>
              </label>

              <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={enableEmotions}
                  onChange={(e) => setEnableEmotions(e.target.checked)}
                  className="h-4 w-4 rounded border-[#1E2D4A] bg-[#09101F] accent-sky-400"
                />
                <span>12 Emotions</span>
              </label>

              <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={enableIdentification}
                  onChange={(e) => setEnableIdentification(e.target.checked)}
                  className="h-4 w-4 rounded border-[#1E2D4A] bg-[#09101F] accent-sky-400"
                />
                <span>Identify Faces</span>
              </label>

              <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showKeypoints}
                  onChange={(e) => setShowKeypoints(e.target.checked)}
                  className="h-4 w-4 rounded border-[#1E2D4A] bg-[#09101F] accent-emerald-500"
                />
                <span>Keypoints</span>
              </label>

              <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={mirrorWebcam}
                  onChange={(e) => setMirrorWebcam(e.target.checked)}
                  className="h-4 w-4 rounded border-[#1E2D4A] bg-[#09101F] accent-blue-500"
                />
                <span>Mirror Video</span>
              </label>

              <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={autoLogEnabled}
                  onChange={(e) => setAutoLogEnabled(e.target.checked)}
                  className="h-4 w-4 rounded border-[#1E2D4A] bg-[#09101F] accent-blue-500"
                />
                <span>Auto-Log</span>
              </label>
            </div>
          </div>

          {/* Local Processing Notice */}
          <div className="px-5 py-3.5 text-xs text-slate-400 leading-relaxed">
            Face detection, 12-emotion classification, and named face identification all run 100% locally in your browser.
          </div>
        </aside>
      </div>

      {/* Bottom Compact Detection History Section */}
      <section
        aria-labelledby="recent-history-heading"
        className="rounded-xl border border-[#1E2D4A] bg-[#0E1729] overflow-hidden"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1E2D4A] px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <h2 id="recent-history-heading" className="text-sm font-semibold text-slate-100">
              Recent Detection History
            </h2>
            <span className="text-slate-600" aria-hidden="true">·</span>
            <span className="font-mono text-xs tabular-nums text-slate-400">
              {history.length} total record{history.length === 1 ? '' : 's'}
            </span>
          </div>

          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={handleQuickExportCsv}
              disabled={history.length === 0}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-400 hover:text-blue-300 disabled:opacity-40"
            >
              <FileSpreadsheet className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Export CSV</span>
            </button>
            <button
              type="button"
              onClick={onOpenFullHistory}
              className="inline-flex items-center gap-1 text-xs font-medium text-slate-300 hover:text-white"
            >
              <span>Full History</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>

        {recentHistory.length === 0 ? (
          <div className="px-5 py-8 text-center text-xs text-slate-400">
            No detection events logged yet. Start the camera or capture a screenshot to record entries.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#1E2D4A] bg-[#0A1221] text-slate-400">
                  <th className="px-5 py-2.5 font-medium">Timestamp</th>
                  <th className="px-4 py-2.5 font-medium">Event</th>
                  <th className="px-4 py-2.5 font-medium">Source</th>
                  <th className="px-4 py-2.5 text-right font-medium">Faces</th>
                  <th className="px-4 py-2.5 font-medium">Emotion</th>
                  <th className="px-4 py-2.5 text-right font-medium">Confidence</th>
                  <th className="px-4 py-2.5 text-right font-medium">FPS</th>
                  <th className="px-5 py-2.5 font-medium">Output</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1E2D4A]/60">
                {recentHistory.map((rec) => (
                  <tr key={rec.id} className="hover:bg-[#131F36]/50 transition-colors">
                    <td className="px-5 py-2.5 font-mono tabular-nums text-slate-300 whitespace-nowrap">
                      {rec.timestamp}
                    </td>
                    <td className="px-4 py-2.5 text-slate-200 whitespace-nowrap">
                      {rec.eventType === 'screenshot'
                        ? 'Screenshot'
                        : rec.eventType === 'saved_faces'
                          ? 'Saved Faces'
                          : 'Auto Log'}
                    </td>
                    <td className="px-4 py-2.5 text-slate-300 whitespace-nowrap">
                      {rec.sourceLabel}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-semibold tabular-nums text-emerald-400">
                      {rec.faceCount}
                    </td>
                    <td className="px-4 py-2.5 font-medium text-sky-300 whitespace-nowrap">
                      {rec.dominantEmotion || '—'}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-emerald-400">
                      {(rec.avgConfidence * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-300">
                      {rec.fps.toFixed(1)}
                    </td>
                    <td className="px-5 py-2.5 text-slate-400 whitespace-nowrap">
                      {rec.screenshotFilename || '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
