import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera,
  Download,
  FlipHorizontal2,
  Trash2,
  Upload,
} from "lucide-react";
import type {
  AnalyzeResponse,
  CameraLayoutMode,
  DetectedAnimal,
  DetectedPerson,
  FeedSourceKind,
  KnownPerson,
  SavedCapture,
  SelectedSnapshot,
  SpectrumMode,
  SurveillanceEvent,
} from "../types";
import {
  applySpectrumFilter,
  boxIoU,
  captureFrameCanvas,
  compressCanvasToDataUrl,
  drawDetectionsOverlay,
  drawSourceCover,
  extractFaceCropWithBounds,
  extractPersonCrops,
  fileToCompressedDataUrl,
  formatTimestampParts,
  pointInPerson,
  projectRefinedFaceBox,
  speakVoiceAlert,
  triggerDownload,
} from "../utils/visionCanvas";
import { ClientMotionTracker } from "../utils/motionTracker";
import {
  PretrainedPersonSegmenter,
  type MediaPipeMaskOutput,
} from "../utils/mediapipeSegmenter";

interface TrackMemory {
  trackId: number;
  box: number[];
  ages: number[];
  genders: string[];
  lastSeen: number;
  loggedStatus: string;
}

interface SurveillanceWorkspaceProps {
  knownPeople: KnownPerson[];
  events: SurveillanceEvent[];
  captures: SavedCapture[];
  loadingCloud: boolean;
  onAddPerson: (payload: {
    name: string;
    batch: string;
    photoDataUrl: string;
    ageEstimate?: string;
    genderEstimate?: string;
  }) => Promise<void>;
  onDeletePerson: (id: string) => Promise<void>;
  onRecordEvents: (
    rows: Array<Omit<SurveillanceEvent, "id" | "ownerId" | "createdAt">>
  ) => Promise<void>;
  onSaveCapture: (
    capture: Omit<SavedCapture, "id" | "ownerId" | "createdAt">
  ) => Promise<void>;
  onDeleteCapture: (id: string) => Promise<void>;
}

const SAMPLE_LOBBY_URL = "/src/assets/images/sample_lobby_feed_1797523508171.jpg";
const SAMPLE_COURTYARD_URL = "/src/assets/images/sample_courtyard_feed_1797523505609.jpg";

export const SurveillanceWorkspace: React.FC<SurveillanceWorkspaceProps> = ({
  knownPeople,
  events,
  captures,
  loadingCloud,
  onAddPerson,
  onDeletePerson,
  onRecordEvents,
  onSaveCapture,
  onDeleteCapture,
}) => {
  // Control Centre state
  const [cameraLayout, setCameraLayout] = useState<CameraLayoutMode>("RGB only");
  const [sourceKind, setSourceKind] = useState<FeedSourceKind>("webcam");
  const [facingMode, setFacingMode] = useState<"environment" | "user">("user");
  const [uploadedMediaUrl, setUploadedMediaUrl] = useState("");
  const [uploadedIsVideo, setUploadedIsVideo] = useState(false);

  const [accuracyMode, setAccuracyMode] = useState<"two_pass" | "single_pass">("two_pass");
  const [segEngine, setSegEngine] = useState<"mediapipe" | "polygon">("mediapipe");
  const [scanIntervalSec, setScanIntervalSec] = useState<number>(2);
  const [cameraLatencyMs, setCameraLatencyMs] = useState<number>(800);
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.4);
  const [matchThreshold, setMatchThreshold] = useState<number>(0.42);
  const [saveKey, setSaveKey] = useState<string>("s");
  const [voiceMessage, setVoiceMessage] = useState<string>("Alert! Unknown person detected.");
  const [ageGenderEnabled, setAgeGenderEnabled] = useState<boolean>(true);
  const [detectAnimals, setDetectAnimals] = useState<boolean>(true);
  const [showMasks, setShowMasks] = useState<boolean>(true);
  const [runAllFeeds, setRunAllFeeds] = useState<boolean>(false);
  const [voiceEnabled, setVoiceEnabled] = useState<boolean>(true);

  const [surveillanceActive, setSurveillanceActive] = useState<boolean>(false);
  const [cameraActive, setCameraActive] = useState<boolean>(false);
  const [cameraError, setCameraError] = useState<string>("");
  const [analyzing, setAnalyzing] = useState<boolean>(false);
  const [noticeText, setNoticeText] = useState<string>(
    "Cloud Vision Engine ready — works anywhere without installing local software. Click START SURVEILLANCE or choose a sample feed."
  );

  // Detections & Selection
  const [people, setPeople] = useState<DetectedPerson[]>([]);
  const [animals, setAnimals] = useState<DetectedAnimal[]>([]);
  const [selectedSnapshot, setSelectedSnapshot] = useState<SelectedSnapshot | null>(null);

  // Arduino Hardware Link
  const [arduinoCode, setArduinoCode] = useState<"0" | "1" | "2" | "3">("0");
  const [returnedVal, setReturnedVal] = useState<string>("IDLE");
  const [serialConnected, setSerialConnected] = useState<boolean>(false);
  const [serialNote, setSerialNote] = useState<string>("");
  const [buzzerActive, setBuzzerActive] = useState<boolean>(false);

  // Person Database enrollment
  const [personName, setPersonName] = useState<string>("");
  const [personBatch, setPersonBatch] = useState<string>("");
  const [pendingRefFiles, setPendingRefFiles] = useState<File[]>([]);
  const [enrolling, setEnrolling] = useState<boolean>(false);
  const [enrollStatus, setEnrollStatus] = useState<string>("");
  const [downloadingCsv, setDownloadingCsv] = useState<boolean>(false);

  // Refs
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const rgbCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rgbOverlayRef = useRef<HTMLCanvasElement | null>(null);
  const irRCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const irLCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const thermalCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastFrameCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const serialWriterRef = useRef<WritableStreamDefaultWriter<Uint8Array> | null>(null);
  const mediaInputRef = useRef<HTMLInputElement | null>(null);
  const enrollInputRef = useRef<HTMLInputElement | null>(null);
  const buzzerTimeoutRef = useRef<number | null>(null);
  const lastVoiceRef = useRef<number>(0);
  const analyzingRef = useRef<boolean>(false);

  // Temporal tracker memory & cooldowns
  const tracksRef = useRef<TrackMemory[]>([]);
  const nextTrackIdRef = useRef<number>(1);
  const lastKnownLogRef = useRef<Record<string, number>>({});
  const lastAnimalLogRef = useRef<Record<string, number>>({});

  // Real-time 60fps motion tracker + camera latency ring buffer
  const motionTrackerRef = useRef<ClientMotionTracker | null>(null);
  if (!motionTrackerRef.current) {
    motionTrackerRef.current = new ClientMotionTracker();
  }
  const livePeopleRef = useRef<DetectedPerson[]>([]);
  const frameBufferRef = useRef<Array<{ ts: number; canvas: HTMLCanvasElement }>>([]);
  const framePoolRef = useRef<HTMLCanvasElement[]>([]);
  const lastPushTsRef = useRef<number>(0);
  const lastTrackTsRef = useRef<number>(0);

  // Pretrained MediaPipe ImageSegmenter for pixel-accurate human silhouettes
  const segmenterRef = useRef<PretrainedPersonSegmenter | null>(null);
  const lastSegMasksRef = useRef<MediaPipeMaskOutput | null>(null);
  const lastSegTsRef = useRef<number>(0);
  const segSourceTagRef = useRef<string>("");

  useEffect(() => {
    if (segEngine !== "mediapipe") return;
    if (!segmenterRef.current) {
      segmenterRef.current = new PretrainedPersonSegmenter();
    }
    void segmenterRef.current.init();
  }, [segEngine]);

  useEffect(() => {
    return () => {
      segmenterRef.current?.dispose();
      segmenterRef.current = null;
    };
  }, []);

  const stopWebcam = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
  }, []);

  const waitForMediaReady = useCallback(
    async (el: HTMLVideoElement | HTMLImageElement | null, timeoutMs = 2500): Promise<boolean> => {
      if (!el) return false;
      const isReady = () =>
        el instanceof HTMLVideoElement
          ? el.readyState >= 2 && el.videoWidth > 0 && el.videoHeight > 0
          : el.complete && el.naturalWidth > 0 && el.naturalHeight > 0;
      if (isReady()) return true;

      const startedAt = Date.now();
      return await new Promise<boolean>((resolve) => {
        const check = () => {
          if (isReady()) {
            resolve(true);
            return;
          }
          if (Date.now() - startedAt >= timeoutMs) {
            resolve(false);
            return;
          }
          window.setTimeout(check, 80);
        };
        check();
      });
    },
    []
  );

  const startWebcam = useCallback(
    async (overrideFacing?: "environment" | "user", autoStartSurveillance = true) => {
      setCameraError("");
      stopWebcam();
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setCameraError("Browser camera API is unavailable; select Lobby or Courtyard sample feed.");
        return false;
      }
      try {
        const mode = overrideFacing || facingMode;
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: mode, width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => undefined);
          await waitForMediaReady(videoRef.current, 2500);
        }
        setCameraActive(true);
        setSourceKind("webcam");
        if (autoStartSurveillance) {
          setSurveillanceActive(true);
          setNoticeText("Camera live — starting Cloud Vision human & face detection...");
        }
        return true;
      } catch (err) {
        setCameraError(
          err instanceof Error ? err.message : "Camera permission denied or no camera found."
        );
        return false;
      }
    },
    [facingMode, stopWebcam, waitForMediaReady]
  );

  useEffect(() => {
    return () => {
      stopWebcam();
      if (buzzerTimeoutRef.current) window.clearTimeout(buzzerTimeoutRef.current);
    };
  }, [stopWebcam]);

  const sendHardwareCode = useCallback(async (code: "0" | "1" | "2" | "3") => {
    setArduinoCode(code);
    setReturnedVal(code);
    if (code === "2" || code === "3") {
      setBuzzerActive(true);
      if (buzzerTimeoutRef.current) window.clearTimeout(buzzerTimeoutRef.current);
      buzzerTimeoutRef.current = window.setTimeout(() => setBuzzerActive(false), 5000);
    } else {
      setBuzzerActive(false);
    }
    if (!serialWriterRef.current) return;
    try {
      await serialWriterRef.current.write(new TextEncoder().encode(`${code}\n`));
    } catch {
      setSerialConnected(false);
      serialWriterRef.current = null;
    }
  }, []);

  const connectArduinoSerial = async () => {
    setSerialNote("");
    const nav = navigator as unknown as {
      serial?: {
        requestPort: () => Promise<{
          open: (opts: { baudRate: number }) => Promise<void>;
          writable: WritableStream<Uint8Array> | null;
        }>;
      };
    };
    if (!nav.serial) {
      setSerialNote("Web Serial requires desktop Chrome or Edge; simulated hardware mode active.");
      return;
    }
    try {
      const port = await nav.serial.requestPort();
      await port.open({ baudRate: 9600 });
      if (port.writable) {
        serialWriterRef.current = port.writable.getWriter();
        setSerialConnected(true);
        await sendHardwareCode(arduinoCode);
      }
    } catch (err) {
      setSerialNote(err instanceof Error ? err.message : "USB Serial cancelled.");
    }
  };

  // Continuous render loop for live camera (with optional latency ring buffer) + 60fps frame-following tracker
  useEffect(() => {
    let rafId = 0;
    const isVideoSource = sourceKind === "webcam" || (sourceKind === "upload" && uploadedIsVideo);

    const renderLoop = () => {
      const activeEl: HTMLVideoElement | HTMLImageElement | null = isVideoSource
        ? videoRef.current
        : imageRef.current;

      const rgbCanvas = rgbCanvasRef.current;
      const rgbOverlay = rgbOverlayRef.current;

      const readyToDraw =
        activeEl &&
        (activeEl instanceof HTMLVideoElement
          ? activeEl.readyState >= 2 && activeEl.videoWidth > 0
          : activeEl.complete && activeEl.naturalWidth > 0);

      if (readyToDraw && rgbCanvas && rgbOverlay) {
        const dstW = 800;
        const dstH = 600;
        if (rgbCanvas.width !== dstW || rgbCanvas.height !== dstH) {
          rgbCanvas.width = dstW;
          rgbCanvas.height = dstH;
          rgbOverlay.width = dstW;
          rgbOverlay.height = dstH;
        }
        const ctx = rgbCanvas.getContext("2d", { willReadFrequently: true });
        if (ctx) {
          if (isVideoSource && cameraLatencyMs > 0) {
            const now = performance.now();
            const minPushGap = Math.max(45, Math.round(cameraLatencyMs / 24));
            if (now - lastPushTsRef.current >= minPushGap) {
              lastPushTsRef.current = now;
              const bufW = 512;
              const bufH = 384;
              let slot = framePoolRef.current.pop();
              if (!slot) {
                slot = document.createElement("canvas");
              }
              if (slot.width !== bufW || slot.height !== bufH) {
                slot.width = bufW;
                slot.height = bufH;
              }
              const sctx = slot.getContext("2d");
              if (sctx) {
                drawSourceCover(sctx, activeEl, bufW, bufH);
                frameBufferRef.current.push({ ts: now, canvas: slot });
              }
              // Drop frames older than latency + small margin, recycling canvases
              const cutoff = now - cameraLatencyMs - 400;
              while (frameBufferRef.current.length > 2 && frameBufferRef.current[0].ts < cutoff) {
                const old = frameBufferRef.current.shift();
                if (old) framePoolRef.current.push(old.canvas);
              }
              // Hard cap to protect memory on mobile devices
              while (frameBufferRef.current.length > 30) {
                const old = frameBufferRef.current.shift();
                if (old) framePoolRef.current.push(old.canvas);
              }
            }

            const targetTs = now - cameraLatencyMs;
            let chosen = frameBufferRef.current[0];
            for (let i = frameBufferRef.current.length - 1; i >= 0; i -= 1) {
              if (frameBufferRef.current[i].ts <= targetTs) {
                chosen = frameBufferRef.current[i];
                break;
              }
            }
            if (chosen) {
              ctx.drawImage(chosen.canvas, 0, 0, dstW, dstH);
            } else {
              drawSourceCover(ctx, activeEl, dstW, dstH);
            }
          } else {
            drawSourceCover(ctx, activeEl, dstW, dstH);
          }

          // Smooth 60fps local motion tracking on video feeds so green/red frames move with the person
          const nowTrack = performance.now();
          if (
            isVideoSource &&
            livePeopleRef.current.length > 0 &&
            motionTrackerRef.current &&
            nowTrack - lastTrackTsRef.current >= 24
          ) {
            lastTrackTsRef.current = nowTrack;
            const tracked = motionTrackerRef.current.trackFrame(rgbCanvas, livePeopleRef.current);
            livePeopleRef.current = tracked;
            // Keep TrackMemory box synchronized with live motion
            for (const p of tracked) {
              const mem = tracksRef.current.find((t) => t.trackId === p.trackId);
              if (mem) {
                mem.box = p.box;
                mem.lastSeen = Date.now();
              }
            }
          }
          // Run pretrained MediaPipe person segmentation on the displayed (latency-synced) frame
          const mp = segmenterRef.current;
          if (segEngine === "mediapipe" && showMasks && mp && mp.isReady()) {
            const nowSeg = performance.now();
            const sourceTag = `${sourceKind}:${uploadedMediaUrl}`;
            const needFresh =
              isVideoSource
                ? nowSeg - lastSegTsRef.current >= 55
                : segSourceTagRef.current !== sourceTag;
            if (needFresh) {
              lastSegTsRef.current = nowSeg;
              segSourceTagRef.current = sourceTag;
              const out = mp.segmentFrame(rgbCanvas, nowSeg);
              if (out) lastSegMasksRef.current = out;
            }
          } else if (segEngine !== "mediapipe") {
            lastSegMasksRef.current = null;
          }
        }

        const activeSegMasks =
          segEngine === "mediapipe" && showMasks ? lastSegMasksRef.current : null;

        drawDetectionsOverlay(
          rgbOverlay,
          livePeopleRef.current,
          animals,
          selectedSnapshot?.person.trackId ?? null,
          showMasks,
          activeSegMasks
        );

        const activeAux: Array<{
          enabled: boolean;
          ref: React.RefObject<HTMLCanvasElement | null>;
          mode: SpectrumMode;
        }> = [
          {
            enabled:
              cameraLayout === "RGB + IR (R)" ||
              cameraLayout === "RGB + IR (R/L) + Thermal",
            ref: irRCanvasRef,
            mode: "ir_r",
          },
          {
            enabled: cameraLayout === "RGB + IR (R/L) + Thermal",
            ref: irLCanvasRef,
            mode: "ir_l",
          },
          {
            enabled: cameraLayout === "RGB + IR (R/L) + Thermal",
            ref: thermalCanvasRef,
            mode: "thermal",
          },
        ];

        for (const ch of activeAux) {
          if (!ch.enabled || !ch.ref.current) continue;
          const c = ch.ref.current;
          const tw = 480;
          const th = 360;
          if (c.width !== tw || c.height !== th) {
            c.width = tw;
            c.height = th;
          }
          const actx = c.getContext("2d", { willReadFrequently: true });
          if (actx) {
            // Draw from displayed rgbCanvas so IR/Thermal match the exact latency buffer
            actx.drawImage(rgbCanvas, 0, 0, tw, th);
            applySpectrumFilter(actx, tw, th, ch.mode);
            if (runAllFeeds) {
              drawDetectionsOverlay(
                c,
                livePeopleRef.current,
                animals,
                selectedSnapshot?.person.trackId ?? null,
                showMasks,
                activeSegMasks
              );
            }
          }
        }
      }
      rafId = requestAnimationFrame(renderLoop);
    };
    rafId = requestAnimationFrame(renderLoop);
    return () => cancelAnimationFrame(rafId);
  }, [
    sourceKind,
    uploadedIsVideo,
    uploadedMediaUrl,
    cameraLayout,
    cameraLatencyMs,
    runAllFeeds,
    animals,
    selectedSnapshot,
    showMasks,
    segEngine,
  ]);

  // Temporal association + median age / majority-vote gender smoothing
  const associateAndSmoothTracks = useCallback((rawPeople: DetectedPerson[]): DetectedPerson[] => {
    const now = Date.now();
    const prevTracks = tracksRef.current.filter((t) => now - t.lastSeen < 10000);
    const pairs: Array<{ score: number; di: number; ti: number }> = [];

    rawPeople.forEach((p, di) => {
      prevTracks.forEach((t, ti) => {
        const iou = boxIoU(t.box, p.box);
        if (iou >= 0.2) pairs.push({ score: iou, di, ti });
      });
    });
    pairs.sort((a, b) => b.score - a.score);

    const usedD = new Set<number>();
    const usedT = new Set<number>();
    const updatedTracks: TrackMemory[] = [];

    const smoothPerson = (p: DetectedPerson, mem: TrackMemory): DetectedPerson => {
      if (p.ageEstimate !== null) {
        mem.ages.push(p.ageEstimate);
        if (mem.ages.length > 10) mem.ages.shift();
      }
      if (p.genderEstimate && p.genderEstimate !== "Unknown") {
        mem.genders.push(p.genderEstimate);
        if (mem.genders.length > 10) mem.genders.shift();
      }
      const sortedAges = [...mem.ages].sort((a, b) => a - b);
      const medianAge =
        sortedAges.length > 0 ? sortedAges[Math.floor(sortedAges.length / 2)] : p.ageEstimate;

      let modeGender = p.genderEstimate;
      if (mem.genders.length > 0) {
        const counts: Record<string, number> = {};
        for (const g of mem.genders) counts[g] = (counts[g] || 0) + 1;
        modeGender = Object.entries(counts).sort((a, b) => b[1] - a[1])[0][0];
      }

      return {
        ...p,
        trackId: mem.trackId,
        trackLabel: `${mem.trackId}`,
        ageEstimate: medianAge,
        genderEstimate: modeGender,
      };
    };

    const result: DetectedPerson[] = new Array(rawPeople.length);

    for (const pair of pairs) {
      if (usedD.has(pair.di) || usedT.has(pair.ti)) continue;
      usedD.add(pair.di);
      usedT.add(pair.ti);
      const mem = prevTracks[pair.ti];
      mem.box = rawPeople[pair.di].box;
      mem.lastSeen = now;
      result[pair.di] = smoothPerson(rawPeople[pair.di], mem);
      updatedTracks.push(mem);
    }

    rawPeople.forEach((p, di) => {
      if (usedD.has(di)) return;
      const tid = nextTrackIdRef.current;
      nextTrackIdRef.current += 1;
      const mem: TrackMemory = {
        trackId: tid,
        box: p.box,
        ages: [],
        genders: [],
        lastSeen: now,
        loggedStatus: "",
      };
      result[di] = smoothPerson(p, mem);
      updatedTracks.push(mem);
    });

    tracksRef.current = updatedTracks;
    return result;
  }, []);

  const runAnalysis = useCallback(async () => {
    if (analyzingRef.current) return;
    const isVideoSource = sourceKind === "webcam" || (sourceKind === "upload" && uploadedIsVideo);
    const activeEl: HTMLVideoElement | HTMLImageElement | null = isVideoSource
      ? videoRef.current
      : imageRef.current;

    if (!activeEl) return;
    const ready = await waitForMediaReady(activeEl, 2000);
    if (!ready) {
      setNoticeText("Waiting for camera feed or media image to finish loading...");
      return;
    }

    // Capture from the displayed (latency-buffered) canvas when available so detections align 1:1
    let captured: { canvas: HTMLCanvasElement; dataUrl: string } | null = null;
    const displayedCanvas = rgbCanvasRef.current;
    if (isVideoSource && displayedCanvas && displayedCanvas.width > 0 && displayedCanvas.height > 0) {
      const snap = document.createElement("canvas");
      snap.width = displayedCanvas.width;
      snap.height = displayedCanvas.height;
      const sctx = snap.getContext("2d");
      if (sctx) {
        sctx.drawImage(displayedCanvas, 0, 0);
        captured = { canvas: snap, dataUrl: snap.toDataURL("image/jpeg", 0.82) };
      }
    }
    if (!captured) {
      captured = captureFrameCanvas(activeEl, "rgb", 800, 600);
    }
    if (!captured) {
      setNoticeText("Waiting for camera feed or media image to finish loading...");
      return;
    }

    // Snapshot where each tracked person was at the exact instant we captured the frame
    const inFlightAnchors = livePeopleRef.current.map((p) => ({
      trackId: p.trackId,
      box: [...p.box],
    }));

    lastFrameCanvasRef.current = captured.canvas;
    analyzingRef.current = true;
    setAnalyzing(true);
    setNoticeText("Scanning camera frame via Cloud Vision...");

    try {
      const enrolledPayload = knownPeople.slice(0, 10).map((p) => ({
        id: p.id,
        name: p.name,
        batch: p.batch,
        photoBase64: p.photoDataUrl,
      }));

      // Pass 1: Full-frame high-precision detection + polygon segmentation
      const res1 = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          imageBase64: captured.dataUrl,
          camera: "rgb",
          detectAnimals,
          confidenceThreshold,
          matchThreshold,
          logToApiBuffer: true,
          knownPeople: enrolledPayload,
        }),
      });
      const data1 = (await res1.json()) as AnalyzeResponse;
      if (!res1.ok || !data1.ok) {
        throw new Error(data1.error || "Cloud Vision analysis failed.");
      }

      let detectedPeople = data1.people || [];
      const detectedAnimals = data1.animals || [];

      // Pass 2: High-resolution Head Crop -> exact hairline-to-chin face framing + identity verification
      if (accuracyMode === "two_pass" && detectedPeople.length > 0) {
        const cropBoundsByIdx = new Map<number, [number, number, number, number]>();
        const cropsToVerify: Array<{ trackIndex: number; imageBase64: string }> = [];
        detectedPeople.forEach((p, idx) => {
          if (p.faceBox && p.faceBox.length === 4) {
            const crop = extractFaceCropWithBounds(captured.canvas, p.faceBox, p.box);
            if (crop) {
              cropBoundsByIdx.set(idx, crop.bounds);
              cropsToVerify.push({ trackIndex: idx, imageBase64: crop.imageBase64 });
            }
          }
        });

        if (cropsToVerify.length > 0) {
          try {
            const res2 = await fetch("/api/verify-faces", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                faceCrops: cropsToVerify,
                knownPeople: enrolledPayload,
                matchThreshold,
              }),
            });
            const data2 = await res2.json();
            if (res2.ok && data2.ok && Array.isArray(data2.results)) {
              for (const vr of data2.results) {
                const idx = Number(vr.trackIndex);
                const target = detectedPeople[idx];
                if (!target) continue;
                const bounds = cropBoundsByIdx.get(idx);
                const projectedFace =
                  bounds && Array.isArray(vr.refinedFaceBox) && vr.refinedFaceBox.length === 4
                    ? projectRefinedFaceBox(vr.refinedFaceBox, bounds, target.box)
                    : null;

                detectedPeople[idx] = {
                  ...target,
                  faceBox: projectedFace || target.faceBox,
                  faceDetected: Boolean(projectedFace) || target.faceDetected,
                  status:
                    enrolledPayload.length > 0
                      ? vr.isMatch
                        ? "known"
                        : "unknown"
                      : target.status,
                  matchedName:
                    enrolledPayload.length > 0 && vr.isMatch
                      ? String(vr.matchedName || "")
                      : "",
                  matchedBatch:
                    enrolledPayload.length > 0 && vr.isMatch
                      ? String(vr.matchedBatch || "")
                      : "",
                  similarity:
                    enrolledPayload.length > 0 && vr.isMatch
                      ? Number(vr.similarity) || 0
                      : 0,
                  ageEstimate: vr.ageEstimate
                    ? Number(vr.ageEstimate)
                    : target.ageEstimate,
                  genderEstimate:
                    vr.genderEstimate && vr.genderEstimate !== "Unknown"
                      ? String(vr.genderEstimate)
                      : target.genderEstimate,
                };
              }
            }
          } catch {
            // Keep Pass 1 detections if Pass 2 fails transiently
          }
        }
      }

      // Smooth tracks (persistent track IDs, median age, majority gender)
      const smoothedPeople = associateAndSmoothTracks(detectedPeople);

      // Reconcile AI identity & refined faceBox with live 60fps-tracked positions so boxes never snap backward
      let nextLivePeople: DetectedPerson[] = smoothedPeople;
      if (isVideoSource && inFlightAnchors.length > 0 && livePeopleRef.current.length > 0) {
        nextLivePeople = smoothedPeople.map((aiPerson) => {
          const anchor = inFlightAnchors.find((a) => boxIoU(a.box, aiPerson.box) >= 0.25);
          if (!anchor) return aiPerson;
          const liveMatch = livePeopleRef.current.find((lp) => lp.trackId === anchor.trackId);
          if (!liveMatch) return aiPerson;

          // Carry the freshly refined faceBox forward by the person's motion since frame capture
          let reconciledFaceBox = liveMatch.faceBox;
          if (aiPerson.faceBox && aiPerson.faceBox.length === 4) {
            const shiftY = liveMatch.box[0] - anchor.box[0];
            const shiftX = liveMatch.box[1] - anchor.box[1];
            const fh = aiPerson.faceBox[2] - aiPerson.faceBox[0];
            const fw = aiPerson.faceBox[3] - aiPerson.faceBox[1];
            const fy1 = Math.max(
              liveMatch.box[0],
              Math.min(liveMatch.box[2] - fh, aiPerson.faceBox[0] + shiftY)
            );
            const fx1 = Math.max(
              liveMatch.box[1],
              Math.min(liveMatch.box[3] - fw, aiPerson.faceBox[1] + shiftX)
            );
            reconciledFaceBox = [
              Math.round(fy1),
              Math.round(fx1),
              Math.round(fy1 + fh),
              Math.round(fx1 + fw),
            ];
          }

          return {
            ...aiPerson,
            trackId: liveMatch.trackId,
            trackLabel: liveMatch.trackLabel,
            box: liveMatch.box,
            faceBox: reconciledFaceBox,
            polygon: liveMatch.polygon,
          };
        });
      }

      // Seed both body & independent face 60fps templates on the current displayed canvas frame
      if (isVideoSource && motionTrackerRef.current && rgbCanvasRef.current && rgbCanvasRef.current.width > 0) {
        motionTrackerRef.current.seedFromDetections(rgbCanvasRef.current, nextLivePeople);
      }
      livePeopleRef.current = nextLivePeople;
      setPeople(nextLivePeople);
      setAnimals(detectedAnimals);

      // Compute Arduino status code deterministically (servo only moves to 90 deg on code 1 = known only)
      const hasKnown = smoothedPeople.some((p) => p.status === "known");
      const hasUnknown = smoothedPeople.some((p) => p.status === "unknown");
      const hasAnimal = detectedAnimals.length > 0;
      const hasAlert = hasUnknown || hasAnimal;
      const nextCode: "0" | "1" | "2" | "3" =
        hasKnown && hasAlert ? "3" : hasAlert ? "2" : hasKnown ? "1" : "0";
      await sendHardwareCode(nextCode);

      if (hasUnknown && voiceEnabled) {
        const now = Date.now();
        if (now - lastVoiceRef.current > 8000) {
          lastVoiceRef.current = now;
          speakVoiceAlert(voiceMessage || "Alert! Unknown person detected.");
        }
      }

      if (smoothedPeople.length > 0) {
        setNoticeText(
          `Detected ${smoothedPeople.length} human(s)${
            detectedAnimals.length > 0 ? ` and ${detectedAnimals.length} animal(s)` : ""
          }. Click any detected person to freeze, segment & crop.`
        );
      } else if (detectedAnimals.length > 0) {
        setNoticeText(`Detected ${detectedAnimals.length} animal(s) in view.`);
      } else {
        setNoticeText("Monitoring active — no humans or animals detected in current frame.");
      }

      // Cooldown-deduplicated event logging
      const nowMs = Date.now();
      const { date, time, dateTime } = formatTimestampParts();
      const rows: Array<Omit<SurveillanceEvent, "id" | "ownerId" | "createdAt">> = [];

      for (const p of smoothedPeople) {
        const mem = tracksRef.current.find((t) => t.trackId === p.trackId);
        if (p.status === "known") {
          const lastLog = lastKnownLogRef.current[p.matchedBatch] || 0;
          if ((mem?.loggedStatus !== "known") || nowMs - lastLog >= 30000) {
            if (mem) mem.loggedStatus = "known";
            lastKnownLogRef.current[p.matchedBatch] = nowMs;
            rows.push({
              dateTime,
              date,
              time,
              event: "Known person detected",
              camera: "RGB",
              personName: p.matchedName,
              batch: p.matchedBatch || "",
              trackId: String(p.trackId),
              species: "",
              ageEstimate: ageGenderEnabled && p.ageEstimate !== null ? String(p.ageEstimate) : "",
              genderEstimate: ageGenderEnabled ? p.genderEstimate || "" : "",
              confidence: p.confidence.toFixed(3),
              arduinoValue: nextCode,
              savedPath: "",
            });
          }
        } else if (p.status === "unknown") {
          const unkKey = `unk-${p.trackId}`;
          const lastUnk = lastKnownLogRef.current[unkKey] || 0;
          if ((mem?.loggedStatus !== "unknown") || nowMs - lastUnk >= 12000) {
            if (mem) mem.loggedStatus = "unknown";
            lastKnownLogRef.current[unkKey] = nowMs;
            rows.push({
              dateTime,
              date,
              time,
              event: "Unknown person detected",
              camera: "RGB",
              personName: "Unknown Person",
              batch: "",
              trackId: String(p.trackId),
              species: "",
              ageEstimate: ageGenderEnabled && p.ageEstimate !== null ? String(p.ageEstimate) : "",
              genderEstimate: ageGenderEnabled ? p.genderEstimate || "" : "",
              confidence: p.confidence.toFixed(3),
              arduinoValue: nextCode,
              savedPath: "",
            });
          }
        }
      }

      for (const a of detectedAnimals) {
        const lastAni = lastAnimalLogRef.current[a.species] || 0;
        if (nowMs - lastAni >= 10000) {
          lastAnimalLogRef.current[a.species] = nowMs;
          rows.push({
            dateTime,
            date,
            time,
            event: "Animal detected",
            camera: "RGB",
            personName: "",
            batch: "",
            trackId: "",
            species: a.species,
            ageEstimate: "",
            genderEstimate: "",
            confidence: a.confidence.toFixed(3),
            arduinoValue: nextCode,
            savedPath: "",
          });
        }
      }

      if (rows.length > 0) {
        await onRecordEvents(rows);
      }
    } catch (err) {
      setNoticeText(err instanceof Error ? err.message : "Cloud Vision error.");
    } finally {
      analyzingRef.current = false;
      setAnalyzing(false);
    }
  }, [
    sourceKind,
    uploadedIsVideo,
    waitForMediaReady,
    detectAnimals,
    confidenceThreshold,
    matchThreshold,
    knownPeople,
    accuracyMode,
    associateAndSmoothTracks,
    sendHardwareCode,
    voiceEnabled,
    voiceMessage,
    ageGenderEnabled,
    onRecordEvents,
  ]);

  // Sequential non-overlapping loop when Surveillance is active
  useEffect(() => {
    if (!surveillanceActive) return;
    let cancelled = false;
    let timerId: number | null = null;

    const tick = async () => {
      if (cancelled) return;
      await runAnalysis();
      if (cancelled) return;
      timerId = window.setTimeout(() => {
        void tick();
      }, Math.max(1.5, scanIntervalSec) * 1000);
    };

    void tick();
    return () => {
      cancelled = true;
      if (timerId !== null) window.clearTimeout(timerId);
    };
  }, [surveillanceActive, scanIntervalSec, sourceKind, uploadedMediaUrl, cameraActive, runAnalysis]);

  const handleToggleSurveillance = async () => {
    if (surveillanceActive) {
      setSurveillanceActive(false);
      await sendHardwareCode("0");
      setNoticeText("Surveillance stopped.");
    } else {
      if (sourceKind === "webcam" && !cameraActive) {
        const ok = await startWebcam(undefined, true);
        if (!ok) return;
      } else {
        setSurveillanceActive(true);
        setNoticeText("Surveillance started — scanning camera feed...");
      }
    }
  };

  const handleSelectHumanClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = rgbOverlayRef.current;
    const currentPeople = livePeopleRef.current.length > 0 ? livePeopleRef.current : people;
    if (!canvas || currentPeople.length === 0) return;
    const rect = canvas.getBoundingClientRect();
    const normX = ((e.clientX - rect.left) / rect.width) * 1000;
    const normY = ((e.clientY - rect.top) / rect.height) * 1000;

    const hits = currentPeople.filter((p) => pointInPerson(p, normY, normX));
    if (hits.length === 0) return;

    const chosen = hits.reduce((best, curr) => {
      const aBest = (best.box[2] - best.box[0]) * (best.box[3] - best.box[1]);
      const aCurr = (curr.box[2] - curr.box[0]) * (curr.box[3] - curr.box[1]);
      return aCurr < aBest ? curr : best;
    });

    // Prefer exact displayed (latency-synced) canvas so cropped face/person match what user clicked
    let frameCanvas: HTMLCanvasElement | null = null;
    if (rgbCanvasRef.current && rgbCanvasRef.current.width > 0) {
      const snap = document.createElement("canvas");
      snap.width = rgbCanvasRef.current.width;
      snap.height = rgbCanvasRef.current.height;
      const sctx = snap.getContext("2d");
      if (sctx) {
        sctx.drawImage(rgbCanvasRef.current, 0, 0);
        frameCanvas = snap;
      }
    }
    if (!frameCanvas) {
      frameCanvas = lastFrameCanvasRef.current;
    }
    if (!frameCanvas) return;

    let segMaskCanvas: HTMLCanvasElement | null = null;
    if (segEngine === "mediapipe" && segmenterRef.current?.isReady()) {
      const freshMask = segmenterRef.current.segmentFrame(frameCanvas, performance.now());
      if (freshMask) {
        lastSegMasksRef.current = freshMask;
        segMaskCanvas = freshMask.maskCanvas;
      } else if (lastSegMasksRef.current) {
        segMaskCanvas = lastSegMasksRef.current.maskCanvas;
      }
    }

    const crops = extractPersonCrops(frameCanvas, chosen, segMaskCanvas);
    setSelectedSnapshot({
      camera: "RGB",
      person: chosen,
      bodyDataUrl: crops.bodyDataUrl,
      cutoutDataUrl: crops.cutoutDataUrl,
      faceDataUrl: crops.faceDataUrl,
      capturedAt: new Date().toLocaleTimeString(),
    });
    const identity = chosen.status === "known" ? chosen.matchedName : "Unknown Person";
    setNoticeText(`Selected ${identity}. Press '${saveKey.toUpperCase()}' or click Save Image.`);
  };

  const handleSaveSelected = useCallback(async () => {
    if (!selectedSnapshot) return;
    const { person } = selectedSnapshot;
    const isKnown = person.status === "known";
    const nameLabel = isKnown ? person.matchedName : "Unknown Person";

    await onSaveCapture({
      camera: selectedSnapshot.camera,
      personName: nameLabel,
      batch: person.matchedBatch || "",
      status: person.status,
      ageEstimate: ageGenderEnabled && person.ageEstimate !== null ? String(person.ageEstimate) : "",
      genderEstimate: ageGenderEnabled ? person.genderEstimate || "" : "",
      confidence: person.confidence.toFixed(3),
      bodyDataUrl: selectedSnapshot.bodyDataUrl,
      faceDataUrl: selectedSnapshot.faceDataUrl,
      cutoutDataUrl: selectedSnapshot.cutoutDataUrl,
    });

    const { date, time, dateTime } = formatTimestampParts();
    const savedPath = `cloud_saved/${nameLabel.replace(/\s+/g, "_")}_${time.replace(/:/g, "")}`;
    await onRecordEvents([
      {
        dateTime,
        date,
        time,
        event: "Manual image save",
        camera: selectedSnapshot.camera,
        personName: nameLabel,
        batch: person.matchedBatch || "",
        trackId: String(person.trackId),
        species: "",
        ageEstimate: ageGenderEnabled && person.ageEstimate !== null ? String(person.ageEstimate) : "",
        genderEstimate: ageGenderEnabled ? person.genderEstimate || "" : "",
        confidence: person.confidence.toFixed(3),
        arduinoValue: arduinoCode,
        savedPath,
      },
    ]);
    setNoticeText(`Saved ${nameLabel} (cropped person, segmented PNG, cropped face) & logged to CSV.`);
  }, [selectedSnapshot, onSaveCapture, onRecordEvents, ageGenderEnabled, arduinoCode]);

  useEffect(() => {
    const keyChar = (saveKey || "s").trim().charAt(0).toLowerCase() || "s";
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT")
      ) {
        return;
      }
      if (e.key.toLowerCase() === keyChar && selectedSnapshot) {
        e.preventDefault();
        void handleSaveSelected();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [saveKey, selectedSnapshot, handleSaveSelected]);

  const clearFeedBuffers = () => {
    while (frameBufferRef.current.length > 0) {
      const item = frameBufferRef.current.pop();
      if (item) framePoolRef.current.push(item.canvas);
    }
    lastPushTsRef.current = 0;
    lastSegMasksRef.current = null;
    segSourceTagRef.current = "";
    motionTrackerRef.current?.clear();
    livePeopleRef.current = [];
  };

  const handleSourceChange = (val: string) => {
    clearFeedBuffers();
    setPeople([]);
    setAnimals([]);
    setSelectedSnapshot(null);
    tracksRef.current = [];
    if (val === "webcam") {
      void startWebcam();
    } else if (val === "upload") {
      stopWebcam();
      mediaInputRef.current?.click();
    } else {
      stopWebcam();
      setSourceKind(val as FeedSourceKind);
    }
  };

  const handleUploadMediaFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    stopWebcam();
    clearFeedBuffers();
    setUploadedMediaUrl(URL.createObjectURL(file));
    setUploadedIsVideo(file.type.startsWith("video/"));
    setSourceKind("upload");
    setPeople([]);
    setAnimals([]);
    setSelectedSnapshot(null);
  };

  const handleEnrollSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!personName.trim() || !personBatch.trim()) {
      setEnrollStatus("Enter both person name and batch / ID number.");
      return;
    }
    if (pendingRefFiles.length === 0) {
      setEnrollStatus("Choose at least one reference face image.");
      return;
    }
    setEnrolling(true);
    setEnrollStatus("Verifying reference face(s) in cloud...");
    let added = 0;
    try {
      for (const file of pendingRefFiles) {
        const compressed = await fileToCompressedDataUrl(file, 420, 52000);
        let ageStr = "";
        let genderStr = "";
        try {
          const chk = await fetch("/api/enroll-check", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ imageBase64: compressed }),
          });
          const data = await chk.json();
          if (data.ok && data.faceDetected) {
            ageStr = data.ageEstimate ? String(data.ageEstimate) : "";
            genderStr = data.genderEstimate || "";
          }
        } catch {
          // Continue saving compressed portrait even if check times out
        }
        await onAddPerson({
          name: personName.trim(),
          batch: personBatch.trim(),
          photoDataUrl: compressed,
          ageEstimate: ageStr,
          genderEstimate: genderStr,
        });
        added += 1;
      }
      setPersonName("");
      setPersonBatch("");
      setPendingRefFiles([]);
      if (enrollInputRef.current) enrollInputRef.current.value = "";
      setEnrollStatus(`Saved ${added} reference image(s) for ${personName.trim()}.`);
    } catch (err) {
      setEnrollStatus(err instanceof Error ? err.message : "Failed saving person data.");
    } finally {
      setEnrolling(false);
    }
  };

  const handleDownloadCsv = async () => {
    setDownloadingCsv(true);
    try {
      const res = await fetch("/api/events/csv", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ events }),
      });
      const csvText = await res.text();
      const blob = new Blob([csvText], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "sentinel_events.csv";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } finally {
      setDownloadingCsv(false);
    }
  };

  const activeImageSrc =
    sourceKind === "sample_lobby"
      ? SAMPLE_LOBBY_URL
      : sourceKind === "sample_courtyard"
      ? SAMPLE_COURTYARD_URL
      : uploadedMediaUrl;

  const greenLedOn = arduinoCode === "1" || arduinoCode === "3";
  const buzzerOn = buzzerActive || arduinoCode === "2" || arduinoCode === "3";
  const saveKeyUpper = (saveKey || "s").trim().charAt(0).toUpperCase() || "S";
  const irREnabled =
    cameraLayout === "RGB + IR (R)" || cameraLayout === "RGB + IR (R/L) + Thermal";
  const irLEnabled = cameraLayout === "RGB + IR (R/L) + Thermal";
  const thermalEnabled = cameraLayout === "RGB + IR (R/L) + Thermal";

  return (
    <div>
      <div className="main-grid">
        {/* LEFT SIDEBAR: CONTROL CENTRE + ARDUINO HARDWARE LINK + PERSON DATABASE */}
        <aside>
          <div className="panel-title">CONTROL CENTRE</div>
          <div className="s-card">
            <div className="s-field">
              <label>Cloud AI Engine URL</label>
              <input
                type="text"
                readOnly
                value={typeof window !== "undefined" ? window.location.origin : ""}
              />
            </div>

            <div className="s-field">
              <label>Camera layout</label>
              <select
                value={cameraLayout}
                onChange={(e) => setCameraLayout(e.target.value as CameraLayoutMode)}
              >
                <option value="RGB only">RGB only</option>
                <option value="RGB + IR (R)">RGB + IR (R)</option>
                <option value="RGB + IR (R/L) + Thermal">RGB + IR (R/L) + Thermal</option>
              </select>
            </div>

            <div className="s-field">
              <label>RGB camera source (zero-install cloud)</label>
              <div style={{ display: "flex", gap: "6px" }}>
                <select
                  value={sourceKind}
                  onChange={(e) => handleSourceChange(e.target.value)}
                >
                  <option value="webcam">Device Camera (0)</option>
                  <option value="sample_lobby">Demo Lobby Feed</option>
                  <option value="sample_courtyard">Demo Courtyard Feed</option>
                  <option value="upload">Uploaded Image / Video</option>
                </select>
                {sourceKind === "webcam" && (
                  <button
                    type="button"
                    onClick={() => {
                      const nextMode = facingMode === "environment" ? "user" : "environment";
                      setFacingMode(nextMode);
                      if (cameraActive) void startWebcam(nextMode, surveillanceActive);
                    }}
                    title="Flip camera"
                    className="s-btn"
                    style={{ width: "42px", padding: "0" }}
                  >
                    <FlipHorizontal2 className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
              <input
                ref={mediaInputRef}
                type="file"
                accept="image/*,video/*"
                onChange={handleUploadMediaFile}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => mediaInputRef.current?.click()}
                className="s-btn"
                style={{ marginTop: "6px", minHeight: "32px" }}
              >
                <Upload className="w-3 h-3" />
                UPLOAD VIDEO / IMAGE
              </button>
            </div>

            <details className="bg-[#081421]/50 border border-[#5886a8]/20 rounded-[9px] px-2.5 py-2 mb-2.5">
              <summary className="cursor-pointer text-[#d8e7f0] text-[11px] font-bold">
                Camera, AI &amp; Hardware settings
              </summary>
              <div className="mt-2.5">
                <div className="s-field">
                  <label>Segmentation model</label>
                  <select
                    value={segEngine}
                    onChange={(e) =>
                      setSegEngine(e.target.value as "mediapipe" | "polygon")
                    }
                  >
                    <option value="mediapipe">MediaPipe Selfie Segmenter (Pretrained)</option>
                    <option value="polygon">Cloud Vision Polygon</option>
                  </select>
                </div>

                <div className="s-field">
                  <label>Cloud Accuracy Pipeline</label>
                  <select
                    value={accuracyMode}
                    onChange={(e) =>
                      setAccuracyMode(e.target.value as "two_pass" | "single_pass")
                    }
                  >
                    <option value="two_pass">High-Accuracy 2-Pass (Box + Face Crop)</option>
                    <option value="single_pass">Fast Single-Pass</option>
                  </select>
                </div>

                <div className="s-field">
                  <label>Camera feed latency ({cameraLatencyMs} ms)</label>
                  <input
                    type="range"
                    min="0"
                    max="4000"
                    step="100"
                    value={cameraLatencyMs}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setCameraLatencyMs(val);
                      if (val === 0) {
                        while (frameBufferRef.current.length > 0) {
                          const item = frameBufferRef.current.pop();
                          if (item) framePoolRef.current.push(item.canvas);
                        }
                      }
                    }}
                    className="w-full accent-[#35d0c1] cursor-pointer"
                  />
                  <div className="flex justify-between text-[10px] text-[#7fa0b8] mt-0.5 tabular-nums">
                    <span>0 ms</span>
                    <span>2000 ms</span>
                    <span>4000 ms</span>
                  </div>
                </div>

                <div className="s-field">
                  <label>Scan interval (seconds)</label>
                  <select
                    value={scanIntervalSec}
                    onChange={(e) => setScanIntervalSec(Number(e.target.value))}
                  >
                    <option value={1}>1s (Fastest)</option>
                    <option value={2}>2s (Responsive)</option>
                    <option value={3}>3s (Balanced)</option>
                    <option value={5}>5s</option>
                    <option value={8}>8s</option>
                  </select>
                </div>

                <div className="s-field">
                  <label>Detection confidence ({confidenceThreshold.toFixed(2)})</label>
                  <input
                    type="number"
                    step="0.05"
                    min="0.1"
                    max="0.95"
                    value={confidenceThreshold}
                    onChange={(e) =>
                      setConfidenceThreshold(
                        Math.max(0.1, Math.min(0.95, Number(e.target.value) || 0.4))
                      )
                    }
                  />
                </div>

                <div className="s-field">
                  <label>Face match threshold ({matchThreshold.toFixed(2)})</label>
                  <input
                    type="number"
                    step="0.02"
                    min="0.25"
                    max="0.9"
                    value={matchThreshold}
                    onChange={(e) =>
                      setMatchThreshold(
                        Math.max(0.25, Math.min(0.9, Number(e.target.value) || 0.42))
                      )
                    }
                  />
                </div>

                <div className="s-field">
                  <label>Assigned Manual Save Key</label>
                  <input
                    type="text"
                    maxLength={1}
                    value={saveKey}
                    onChange={(e) => setSaveKey(e.target.value || "s")}
                  />
                </div>

                <div className="s-field">
                  <label>Voice alert message</label>
                  <input
                    type="text"
                    value={voiceMessage}
                    onChange={(e) => setVoiceMessage(e.target.value)}
                  />
                </div>

                <label className="flex items-center gap-2 mb-2 text-[11px] text-[#c5d6e6] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={ageGenderEnabled}
                    onChange={(e) => setAgeGenderEnabled(e.target.checked)}
                    className="accent-[#35d0c1]"
                  />
                  Cloud Age &amp; Gender estimation
                </label>
                <label className="flex items-center gap-2 mb-2 text-[11px] text-[#c5d6e6] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={detectAnimals}
                    onChange={(e) => setDetectAnimals(e.target.checked)}
                    className="accent-[#35d0c1]"
                  />
                  Detect animals
                </label>
                <label className="flex items-center gap-2 mb-2 text-[11px] text-[#c5d6e6] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showMasks}
                    onChange={(e) => setShowMasks(e.target.checked)}
                    className="accent-[#35d0c1]"
                  />
                  Show segmentation masks
                </label>
                <label className="flex items-center gap-2 mb-2 text-[11px] text-[#c5d6e6] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={runAllFeeds}
                    onChange={(e) => setRunAllFeeds(e.target.checked)}
                    className="accent-[#35d0c1]"
                  />
                  Run AI on all connected feeds
                </label>
                <label className="flex items-center gap-2 mb-1 text-[11px] text-[#c5d6e6] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={voiceEnabled}
                    onChange={(e) => setVoiceEnabled(e.target.checked)}
                    className="accent-[#35d0c1]"
                  />
                  Voice alert for unknown person
                </label>
              </div>
            </details>

            <button
              type="button"
              onClick={() => void handleToggleSurveillance()}
              className={`s-btn ${surveillanceActive ? "s-btn-danger" : "s-btn-primary"}`}
            >
              {surveillanceActive ? "■ STOP SURVEILLANCE" : "▶ START SURVEILLANCE"}
            </button>

            <button
              type="button"
              onClick={() => void runAnalysis()}
              disabled={analyzing}
              className="s-btn"
              style={{ marginTop: "8px", minHeight: "34px" }}
            >
              {analyzing ? "SCANNING FRAME..." : "SCAN SINGLE FRAME NOW"}
            </button>
          </div>

          <div className="panel-title">ARDUINO HARDWARE LINK</div>
          <div className="s-card">
            <div className="detail-card" style={{ marginTop: 0 }}>
              <div className="detail-row">
                <span>PORT / STATUS</span>
                <strong>{serialConnected ? "USB SERIAL (CONNECTED)" : "CLOUD / SIMULATED"}</strong>
              </div>
              <div className="detail-row">
                <span>SENT COMMAND</span>
                <strong className="tabular-nums">{arduinoCode}</strong>
              </div>
              <div className="detail-row">
                <span>RETURNED VALUE</span>
                <strong className="tabular-nums">{returnedVal}</strong>
              </div>
            </div>

            <div className="flex justify-between gap-2 mb-2.5">
              <span className={`s-pill ${greenLedOn ? "success" : ""}`}>
                ● GREEN LED (D9): {greenLedOn ? "ON" : "OFF"}
              </span>
              <span className={`s-pill ${buzzerOn ? "danger" : ""}`}>
                ● BUZZER 5S (D8): {buzzerOn ? "ON" : "OFF"}
              </span>
            </div>

            <div className="grid grid-cols-3 gap-1.5 mb-2">
              <button
                type="button"
                onClick={() => void sendHardwareCode("1")}
                className="s-btn"
                style={{ padding: "6px", lineHeight: 1.25 }}
              >
                TEST 1 (KNOWN)
              </button>
              <button
                type="button"
                onClick={() => void sendHardwareCode("2")}
                className="s-btn"
                style={{ padding: "6px", lineHeight: 1.25 }}
              >
                TEST 2 (5S)
              </button>
              <button
                type="button"
                onClick={() => void sendHardwareCode("0")}
                className="s-btn"
                style={{ padding: "6px", lineHeight: 1.25 }}
              >
                CLEAR (0)
              </button>
            </div>

            <button
              type="button"
              onClick={() => void connectArduinoSerial()}
              className="s-btn"
              style={{ minHeight: "32px" }}
            >
              {serialConnected ? "USB SERIAL LINKED (9600)" : "CONNECT USB ARDUINO (WEB SERIAL)"}
            </button>
            <a
              href="/sentinel_arduino.ino"
              download="sentinel_arduino.ino"
              className="s-btn"
              style={{ minHeight: "32px", marginTop: "6px", textDecoration: "none" }}
            >
              <Download className="w-3 h-3" />
              DOWNLOAD ARDUINO SKETCH (.INO)
            </a>
            {serialNote && (
              <p className="text-[10px] text-amber-300 mt-2 leading-snug">{serialNote}</p>
            )}
          </div>

          <div className="panel-title">PERSON DATABASE</div>
          <div className="s-card">
            <details
              open
              className="bg-[#081421]/50 border border-[#5886a8]/20 rounded-[9px] px-2.5 py-2 mb-2.5"
            >
              <summary className="cursor-pointer text-[#d8e7f0] text-[11px] font-bold">
                ＋ Upload known-person data
              </summary>
              <form onSubmit={(e) => void handleEnrollSubmit(e)} style={{ marginTop: "10px" }}>
                <div className="s-field">
                  <label>Person name</label>
                  <input
                    type="text"
                    placeholder="e.g. Aarav Sharma"
                    value={personName}
                    onChange={(e) => setPersonName(e.target.value)}
                    maxLength={100}
                  />
                </div>
                <div className="s-field">
                  <label>Batch / ID number</label>
                  <input
                    type="text"
                    placeholder="e.g. B-204"
                    value={personBatch}
                    onChange={(e) => setPersonBatch(e.target.value)}
                    maxLength={64}
                  />
                </div>
                <div className="s-field">
                  <label>Reference face images</label>
                  <input
                    ref={enrollInputRef}
                    type="file"
                    accept="image/*"
                    multiple
                    onChange={(e) => {
                      const list = Array.from(e.target.files || []);
                      setPendingRefFiles(list);
                      setEnrollStatus(
                        list.length > 0 ? `${list.length} reference file(s) selected.` : ""
                      );
                    }}
                    className="w-full bg-[#0b1928] text-[#e8f1f7] border border-[#2c435a] rounded-[8px] px-2.5 py-1.5 text-[11px] file:mr-2.5 file:py-1 file:px-2.5 file:rounded file:border-0 file:text-[11px] file:font-semibold file:bg-slate-200 file:text-slate-900"
                  />
                </div>
                {enrollStatus && (
                  <p className="text-[11px] text-[#9fe8df] mb-2 leading-snug">{enrollStatus}</p>
                )}
                <button
                  type="submit"
                  disabled={enrolling}
                  className="s-btn s-btn-primary"
                >
                  {enrolling ? "VERIFYING & SAVING..." : "SAVE PERSON DATA"}
                </button>
              </form>
            </details>

            <details className="bg-[#081421]/50 border border-[#5886a8]/20 rounded-[9px] px-2.5 py-2">
              <summary className="cursor-pointer text-[#d8e7f0] text-[11px] font-bold">
                View known-person database ({knownPeople.length})
              </summary>
              <div className="mt-2 space-y-2 max-h-56 overflow-y-auto sentinel-scroll">
                {knownPeople.length === 0 ? (
                  <div className="text-[11px] text-[#8ea6ba]">No known people registered yet.</div>
                ) : (
                  knownPeople.map((person) => (
                    <div
                      key={person.id}
                      className="flex items-center justify-between gap-2 p-1.5 rounded-lg bg-[#0b1928] border border-[#2c435a]/70"
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        <img
                          src={person.photoDataUrl}
                          alt={person.name}
                          referrerPolicy="no-referrer"
                          className="w-8 h-8 rounded object-cover shrink-0"
                        />
                        <div className="min-w-0">
                          <div className="text-[11px] font-semibold text-white truncate">
                            {person.name}
                          </div>
                          <div className="text-[10px] font-mono text-[#8ea6ba] truncate">
                            Batch {person.batch}
                          </div>
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => void onDeletePerson(person.id)}
                        aria-label={`Delete ${person.name}`}
                        className="p-1 text-slate-400 hover:text-rose-400 shrink-0"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))
                )}
              </div>
            </details>
          </div>
        </aside>

        {/* MAIN RIGHT AREA: WORKSPACE HEADING + SELECTED PERSON + 2x2 CAMERA CHANNELS */}
        <main>
          <div className="workspace-heading">
            <div>
              <div className="workspace-title">SURVEILLANCE WORKSPACE</div>
              <div className="workspace-caption">
                Click any detected human in a live camera feed to freeze, segment &amp; crop ONLY
                that person, then press <strong>{saveKeyUpper}</strong> to save manually.
              </div>
            </div>
            <button
              type="button"
              onClick={() =>
                setCameraLayout((l) =>
                  l === "RGB only" ? "RGB + IR (R/L) + Thermal" : "RGB only"
                )
              }
              className="workspace-chip cursor-pointer"
            >
              SAVE KEY: {saveKeyUpper} ·{" "}
              {cameraLayout === "RGB only" ? "4-CHANNEL VIEW" : "ACTIVE SPECTRUMS"}
            </button>
          </div>

          <div className="notice-bar">{noticeText}</div>

          <div className="workspace-grid">
            {/* SELECTED PERSON COLUMN */}
            <section>
              <div className="panel-title">SELECTED PERSON</div>

              <div className="camera-box" style={{ marginBottom: "10px" }}>
                <div className="camera-label">
                  <span className="camera-label-left">CROPPED FACE PHOTO</span>
                </div>
                {selectedSnapshot?.faceDataUrl ? (
                  <img
                    src={selectedSnapshot.faceDataUrl}
                    alt="Cropped face"
                    referrerPolicy="no-referrer"
                    className="w-full h-[180px] object-contain bg-[#142232] block"
                  />
                ) : (
                  <div className="camera-placeholder" style={{ height: "180px", aspectRatio: "auto" }}>
                    <span>No person selected</span>
                  </div>
                )}
              </div>

              <div className="camera-box" style={{ marginBottom: "10px" }}>
                <div className="camera-label">
                  <span className="camera-label-left">DETAILS OF PERSON SELECTED</span>
                </div>
                <div className="detail-card" style={{ margin: "8px" }}>
                  <div className="detail-row">
                    <span>IDENTITY</span>
                    <strong>
                      {selectedSnapshot
                        ? selectedSnapshot.person.status === "known"
                          ? selectedSnapshot.person.matchedName
                          : "Unknown Person"
                        : "—"}
                    </strong>
                  </div>
                  <div className="detail-row">
                    <span>BATCH / ID</span>
                    <strong className="tabular-nums">
                      {selectedSnapshot?.person.matchedBatch || "—"}
                    </strong>
                  </div>
                  <div className="detail-row">
                    <span>CLASSIFICATION</span>
                    <strong
                      style={{
                        color:
                          selectedSnapshot?.person.status === "known"
                            ? "#45d38c"
                            : selectedSnapshot?.person.status === "unknown"
                            ? "#ff7f89"
                            : undefined,
                      }}
                    >
                      {selectedSnapshot ? selectedSnapshot.person.status.toUpperCase() : "—"}
                    </strong>
                  </div>
                  <div className="detail-row">
                    <span>TRACK / CAMERA</span>
                    <strong className="tabular-nums">
                      {selectedSnapshot
                        ? `${selectedSnapshot.person.trackId} · ${selectedSnapshot.camera}`
                        : "—"}
                    </strong>
                  </div>
                  <div className="detail-row">
                    <span>AGE ESTIMATE</span>
                    <strong className="tabular-nums">
                      {selectedSnapshot &&
                      ageGenderEnabled &&
                      selectedSnapshot.person.ageEstimate !== null
                        ? selectedSnapshot.person.ageEstimate
                        : "—"}
                    </strong>
                  </div>
                  <div className="detail-row">
                    <span>GENDER ESTIMATE</span>
                    <strong>
                      {selectedSnapshot && ageGenderEnabled
                        ? selectedSnapshot.person.genderEstimate || "—"
                        : "—"}
                    </strong>
                  </div>
                  <div className="detail-row">
                    <span>DETECTION CONFIDENCE</span>
                    <strong className="tabular-nums">
                      {selectedSnapshot
                        ? `${(selectedSnapshot.person.confidence * 100).toFixed(1)}%`
                        : "—"}
                    </strong>
                  </div>
                  <div className="detail-row">
                    <span>FACE / MATCH SCORE</span>
                    <strong className="tabular-nums">
                      {selectedSnapshot
                        ? selectedSnapshot.person.faceDetected
                          ? selectedSnapshot.person.status === "known"
                            ? `Detected · ${selectedSnapshot.person.similarity.toFixed(3)}`
                            : "Detected · —"
                          : "Not visible"
                        : "—"}
                    </strong>
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2 mb-2.5">
                <div className="camera-box">
                  <div className="camera-label">
                    <span className="camera-label-left">CROPPED PERSON</span>
                  </div>
                  {selectedSnapshot?.bodyDataUrl ? (
                    <img
                      src={selectedSnapshot.bodyDataUrl}
                      alt="Cropped person"
                      referrerPolicy="no-referrer"
                      className="w-full h-[170px] object-contain bg-[#142232] block"
                    />
                  ) : (
                    <div
                      className="camera-placeholder"
                      style={{ height: "170px", aspectRatio: "auto" }}
                    >
                      <span>Waiting</span>
                    </div>
                  )}
                </div>

                <div className="camera-box">
                  <div className="camera-label">
                    <span className="camera-label-left">SEGMENTED PERSON</span>
                  </div>
                  {selectedSnapshot?.cutoutDataUrl ? (
                    <img
                      src={selectedSnapshot.cutoutDataUrl}
                      alt="Segmented person"
                      referrerPolicy="no-referrer"
                      className="w-full h-[170px] object-contain bg-[#142232] block"
                    />
                  ) : (
                    <div
                      className="camera-placeholder"
                      style={{ height: "170px", aspectRatio: "auto" }}
                    >
                      <span>Waiting</span>
                    </div>
                  )}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={!selectedSnapshot}
                  onClick={() => void handleSaveSelected()}
                  className="s-btn s-btn-primary"
                >
                  ⬇ SAVE IMAGE ({saveKeyUpper})
                </button>
                <button
                  type="button"
                  disabled={!selectedSnapshot}
                  onClick={() => setSelectedSnapshot(null)}
                  className="s-btn"
                >
                  CLEAR SELECTION
                </button>
              </div>
            </section>

            {/* LIVE CAMERA CHANNELS (2x2 GRID + 3 METRIC CARDS) */}
            <section>
              <div className="panel-title">LIVE CAMERA CHANNELS</div>

              {/* Hidden source elements */}
              <video
                ref={videoRef}
                src={sourceKind === "upload" && uploadedIsVideo ? uploadedMediaUrl : undefined}
                autoPlay
                loop
                muted
                playsInline
                className="hidden"
              />
              {sourceKind !== "webcam" && !(sourceKind === "upload" && uploadedIsVideo) && (
                <img
                  ref={imageRef}
                  src={activeImageSrc}
                  alt="Active surveillance feed"
                  crossOrigin="anonymous"
                  referrerPolicy="no-referrer"
                  className="hidden"
                />
              )}

              <div className="camera-grid">
                {/* RGB CAMERA */}
                <div className="camera-box">
                  <div className="camera-label">
                    <span className="camera-label-left">RGB CAMERA</span>
                    <span
                      style={{
                        color:
                          analyzing
                            ? "#9fe8df"
                            : sourceKind !== "webcam" || cameraActive
                            ? "#35d0c1"
                            : "#6f8499",
                      }}
                    >
                      {analyzing
                        ? `LIVE · SCANNING${cameraLatencyMs > 0 ? ` · ${cameraLatencyMs}ms` : ""}`
                        : sourceKind !== "webcam" || cameraActive
                        ? `LIVE${cameraLatencyMs > 0 && (sourceKind === "webcam" || (sourceKind === "upload" && uploadedIsVideo)) ? ` · ${cameraLatencyMs}ms DELAY` : ""}`
                        : "STANDBY"}
                    </span>
                  </div>
                  <div className="relative aspect-[4/3] bg-[#091523]">
                    <canvas ref={rgbCanvasRef} className="w-full h-full block" />
                    <canvas
                      ref={rgbOverlayRef}
                      onClick={handleSelectHumanClick}
                      className="absolute inset-0 w-full h-full cursor-crosshair"
                    />
                    <span className="pointer-events-none absolute top-2.5 left-3 text-xs font-semibold text-white drop-shadow">
                      RGB CAMERA
                    </span>

                    {sourceKind === "webcam" && !cameraActive && (
                      <div className="camera-placeholder absolute inset-0">
                        <Camera className="w-6 h-6 text-[#6f8499] mb-1" />
                        <span className="text-center px-4">
                          {cameraError || "Awaiting device camera"}
                        </span>
                        <div className="flex gap-2 mt-2">
                          <button
                            type="button"
                            onClick={() => void startWebcam(undefined, true)}
                            className="px-3 py-1.5 text-[10px] font-bold bg-[#35d0c1] text-[#06201f] rounded-md cursor-pointer"
                          >
                            ENABLE CAMERA
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              handleSourceChange("sample_lobby");
                              setSurveillanceActive(true);
                            }}
                            className="px-3 py-1.5 text-[10px] font-bold bg-[#1a3046] text-[#eaf4fa] border border-[#36516a] rounded-md cursor-pointer"
                          >
                            USE DEMO FEED
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                </div>

                {/* IR (R) CAMERA */}
                <div className="camera-box">
                  <div className="camera-label">
                    <span className="camera-label-left">IR (R) CAMERA</span>
                    <span style={{ color: irREnabled ? "#35d0c1" : "#6f8499" }}>
                      {irREnabled ? "LIVE" : "STANDBY"}
                    </span>
                  </div>
                  {irREnabled ? (
                    <div className="aspect-[4/3] bg-[#091523]">
                      <canvas ref={irRCanvasRef} className="w-full h-full block" />
                    </div>
                  ) : (
                    <div className="camera-placeholder">
                      <span>CAMERA NOT CONNECTED</span>
                    </div>
                  )}
                </div>

                {/* IR (L) CAMERA */}
                <div className="camera-box">
                  <div className="camera-label">
                    <span className="camera-label-left">IR (L) CAMERA</span>
                    <span style={{ color: irLEnabled ? "#35d0c1" : "#6f8499" }}>
                      {irLEnabled ? "LIVE" : "STANDBY"}
                    </span>
                  </div>
                  {irLEnabled ? (
                    <div className="aspect-[4/3] bg-[#091523]">
                      <canvas ref={irLCanvasRef} className="w-full h-full block" />
                    </div>
                  ) : (
                    <div className="camera-placeholder">
                      <span>CAMERA NOT CONNECTED</span>
                    </div>
                  )}
                </div>

                {/* THERMAL CAMERA */}
                <div className="camera-box">
                  <div className="camera-label">
                    <span className="camera-label-left">THERMAL CAMERA</span>
                    <span style={{ color: thermalEnabled ? "#35d0c1" : "#6f8499" }}>
                      {thermalEnabled ? "LIVE" : "STANDBY"}
                    </span>
                  </div>
                  {thermalEnabled ? (
                    <div className="aspect-[4/3] bg-[#091523]">
                      <canvas ref={thermalCanvasRef} className="w-full h-full block" />
                    </div>
                  ) : (
                    <div className="camera-placeholder">
                      <span>CAMERA NOT CONNECTED</span>
                    </div>
                  )}
                </div>
              </div>

              {/* 3 SUMMARY METRICS */}
              <div className="metrics-grid">
                <div className="metric-card">
                  <div className="metric-label">Humans in view</div>
                  <div className="metric-value tabular-nums">{people.length}</div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Unknown persons</div>
                  <div className="metric-value tabular-nums" style={{ color: "#ff7f89" }}>
                    {people.filter((p) => p.status === "unknown").length}
                  </div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Animals in view</div>
                  <div className="metric-value tabular-nums" style={{ color: "#f4b65f" }}>
                    {animals.length}
                  </div>
                </div>
              </div>
            </section>
          </div>
        </main>
      </div>

      {/* SAVED CAPTURES GALLERY WHEN PRESENT */}
      {captures.length > 0 && (
        <section className="mt-5">
          <div className="panel-title">MANUALLY SAVED CAPTURES ({captures.length})</div>
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3">
            {captures.map((cap) => (
              <div key={cap.id} className="s-card" style={{ marginBottom: 0, padding: "8px" }}>
                <img
                  src={cap.bodyDataUrl}
                  alt={cap.personName}
                  referrerPolicy="no-referrer"
                  className="w-full h-24 object-cover rounded-lg bg-[#08111c] mb-2"
                />
                <div className="flex items-center justify-between gap-1 text-[11px]">
                  <span className="font-semibold text-white truncate">{cap.personName}</span>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <button
                      type="button"
                      onClick={() =>
                        triggerDownload(
                          cap.cutoutDataUrl || cap.bodyDataUrl,
                          `${cap.personName.replace(/\s+/g, "_")}.jpg`
                        )
                      }
                      aria-label="Download capture"
                      className="text-[#35d0c1] hover:text-white"
                    >
                      <Download className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => void onDeleteCapture(cap.id)}
                      aria-label="Delete capture"
                      className="text-slate-400 hover:text-rose-400"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* BOTTOM GRID: AUTOMATIC EVENT LOG (CSV) + SYSTEM INFORMATION */}
      <section className="bottom-grid">
        <div>
          <div className="flex justify-between items-center mb-2">
            <div className="panel-title" style={{ margin: 0 }}>
              AUTOMATIC EVENT LOG (CSV)
            </div>
            <button
              type="button"
              onClick={() => void handleDownloadCsv()}
              disabled={downloadingCsv}
              className="s-btn"
              style={{ width: "auto", minHeight: "32px" }}
            >
              ⬇ {downloadingCsv ? "EXPORTING..." : "DOWNLOAD EVENT CSV"}
            </button>
          </div>
          <div className="table-wrap sentinel-scroll">
            <table className="w-full border-collapse text-[11px]">
              <thead>
                <tr>
                  <th className="sticky top-0 bg-[#14263b] text-[#a8bfd4] text-left py-2 px-2.5 border-b border-[#5886a8]/25 text-[10px] uppercase tracking-wider">
                    Date &amp; Time
                  </th>
                  <th className="sticky top-0 bg-[#14263b] text-[#a8bfd4] text-left py-2 px-2.5 border-b border-[#5886a8]/25 text-[10px] uppercase tracking-wider">
                    Event
                  </th>
                  <th className="sticky top-0 bg-[#14263b] text-[#a8bfd4] text-left py-2 px-2.5 border-b border-[#5886a8]/25 text-[10px] uppercase tracking-wider">
                    Name
                  </th>
                  <th className="sticky top-0 bg-[#14263b] text-[#a8bfd4] text-left py-2 px-2.5 border-b border-[#5886a8]/25 text-[10px] uppercase tracking-wider">
                    Batch / ID
                  </th>
                  <th className="sticky top-0 bg-[#14263b] text-[#a8bfd4] text-left py-2 px-2.5 border-b border-[#5886a8]/25 text-[10px] uppercase tracking-wider">
                    Species
                  </th>
                  <th className="sticky top-0 bg-[#14263b] text-[#a8bfd4] text-left py-2 px-2.5 border-b border-[#5886a8]/25 text-[10px] uppercase tracking-wider">
                    Age
                  </th>
                  <th className="sticky top-0 bg-[#14263b] text-[#a8bfd4] text-left py-2 px-2.5 border-b border-[#5886a8]/25 text-[10px] uppercase tracking-wider">
                    Gender
                  </th>
                  <th className="sticky top-0 bg-[#14263b] text-[#a8bfd4] text-left py-2 px-2.5 border-b border-[#5886a8]/25 text-[10px] uppercase tracking-wider">
                    Arduino Val
                  </th>
                  <th className="sticky top-0 bg-[#14263b] text-[#a8bfd4] text-left py-2 px-2.5 border-b border-[#5886a8]/25 text-[10px] uppercase tracking-wider">
                    Saved Image Path
                  </th>
                </tr>
              </thead>
              <tbody>
                {loadingCloud ? (
                  <tr>
                    <td colSpan={9} className="text-center py-4 text-[#91a6bb]">
                      Loading cloud event log...
                    </td>
                  </tr>
                ) : events.length === 0 ? (
                  <tr>
                    <td colSpan={9} className="text-center py-4 text-[#91a6bb]">
                      No events recorded yet.
                    </td>
                  </tr>
                ) : (
                  events.map((ev) => (
                    <tr key={ev.id} className="hover:bg-[#14263b]/60">
                      <td className="py-1.5 px-2.5 border-b border-[#91a6bb]/10 text-[#e4eef7] font-mono tabular-nums whitespace-nowrap">
                        {ev.dateTime}
                      </td>
                      <td className="py-1.5 px-2.5 border-b border-[#91a6bb]/10 text-[#e4eef7] whitespace-nowrap">
                        {ev.event}
                      </td>
                      <td className="py-1.5 px-2.5 border-b border-[#91a6bb]/10 text-[#e4eef7] whitespace-nowrap">
                        {ev.personName || "—"}
                      </td>
                      <td className="py-1.5 px-2.5 border-b border-[#91a6bb]/10 text-[#e4eef7] font-mono tabular-nums">
                        {ev.batch || "—"}
                      </td>
                      <td className="py-1.5 px-2.5 border-b border-[#91a6bb]/10 text-[#e4eef7]">
                        {ev.species || "—"}
                      </td>
                      <td className="py-1.5 px-2.5 border-b border-[#91a6bb]/10 text-[#e4eef7] font-mono tabular-nums">
                        {ev.ageEstimate || "—"}
                      </td>
                      <td className="py-1.5 px-2.5 border-b border-[#91a6bb]/10 text-[#e4eef7]">
                        {ev.genderEstimate || "—"}
                      </td>
                      <td className="py-1.5 px-2.5 border-b border-[#91a6bb]/10 text-[#e4eef7] font-mono tabular-nums">
                        {ev.arduinoValue || "0"}
                      </td>
                      <td className="py-1.5 px-2.5 border-b border-[#91a6bb]/10 text-[#e4eef7] font-mono truncate max-w-[200px]">
                        {ev.savedPath || "—"}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="s-card" style={{ marginBottom: 0 }}>
          <div className="panel-title" style={{ marginTop: 0 }}>
            SYSTEM INFORMATION
          </div>
          <div className="text-[11px] text-[#8ea6ba] leading-[1.55] space-y-2">
            <p>
              • <strong className="text-[#dce9f3]">Person Segmentation:</strong>{" "}
              Pretrained MediaPipe ImageSegmenter (`selfie_segmenter_landscape`) pixel masks &amp;
              transparent PNG cutouts
            </p>
            <p>
              • <strong className="text-[#dce9f3]">Face Recognition:</strong> High-Res Face Crop
              Verification (`gemini-3.5-flash-lite`) + IoU temporal track smoothing
            </p>
            <p>
              • <strong className="text-[#dce9f3]">Age &amp; Gender Estimation:</strong> Rolling
              median age &amp; majority-vote gender across tracked frames
            </p>
            <p>
              • <strong className="text-[#dce9f3]">Voice Alert:</strong> Browser Web Speech API on
              unknown person detection (zero downloads)
            </p>
            <p>
              • <strong className="text-[#dce9f3]">Arduino Output:</strong> `1` = Green LED (D9),
              `2` = 5s Buzzer (D8) via Web Serial or Cloud Signal
            </p>
            <p>
              • <strong className="text-[#dce9f3]">Deployment:</strong> Zero-Install Cloud Web
              Control Node + REST API + Firebase Firestore Sync
            </p>
          </div>
        </div>
      </section>
    </div>
  );
};
