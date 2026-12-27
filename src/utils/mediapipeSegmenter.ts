import { FilesetResolver, ImageSegmenter } from "@mediapipe/tasks-vision";

const MEDIAPIPE_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";
const SELFIE_LANDSCAPE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite";

export interface MediaPipeMaskOutput {
  maskCanvas: HTMLCanvasElement;
  edgeCanvas: HTMLCanvasElement;
  width: number;
  height: number;
  hasForeground: boolean;
}

/**
 * Lightweight browser wrapper around Google's pretrained MediaPipe ImageSegmenter
 * (selfie_segmenter_landscape float16, ~250 KB) for real-time pixel-accurate
 * human silhouette segmentation and transparent PNG background removal.
 */
export class PretrainedPersonSegmenter {
  private segmenter: ImageSegmenter | null = null;
  private initPromise: Promise<boolean> | null = null;
  private failed = false;
  private ready = false;
  private lastTimestampMs = -1;

  private maskCanvas: HTMLCanvasElement;
  private maskCtx: CanvasRenderingContext2D | null;
  private edgeCanvas: HTMLCanvasElement;
  private edgeCtx: CanvasRenderingContext2D | null;
  private maskImageData: ImageData | null = null;
  private edgeImageData: ImageData | null = null;
  private alphaGrid: Uint8Array | null = null;

  constructor() {
    this.maskCanvas = document.createElement("canvas");
    this.maskCtx = this.maskCanvas.getContext("2d", { willReadFrequently: true });
    this.edgeCanvas = document.createElement("canvas");
    this.edgeCtx = this.edgeCanvas.getContext("2d", { willReadFrequently: true });
  }

  public isReady(): boolean {
    return this.ready;
  }

  public hasFailed(): boolean {
    return this.failed;
  }

  public async init(): Promise<boolean> {
    if (this.ready) return true;
    if (this.failed) return false;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
        try {
          this.segmenter = await ImageSegmenter.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: SELFIE_LANDSCAPE_MODEL_URL,
              delegate: "GPU",
            },
            runningMode: "VIDEO",
            outputCategoryMask: false,
            outputConfidenceMasks: true,
          });
        } catch {
          // Graceful CPU fallback on devices without WebGL2/GPU delegate support
          this.segmenter = await ImageSegmenter.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: SELFIE_LANDSCAPE_MODEL_URL,
              delegate: "CPU",
            },
            runningMode: "VIDEO",
            outputCategoryMask: false,
            outputConfidenceMasks: true,
          });
        }
        this.ready = true;
        return true;
      } catch (err) {
        console.warn("MediaPipe ImageSegmenter failed to initialize:", err);
        this.failed = true;
        return false;
      }
    })();

    return this.initPromise;
  }

  /**
   * Run MediaPipe person segmentation on the given canvas frame and write a
   * smooth anti-aliased alpha mask + crisp 1px silhouette contour.
   */
  public segmentFrame(
    sourceCanvas: HTMLCanvasElement,
    timestampMs: number
  ): MediaPipeMaskOutput | null {
    if (!this.ready || !this.segmenter || !this.maskCtx || !this.edgeCtx) {
      return null;
    }
    if (!sourceCanvas.width || !sourceCanvas.height) {
      return null;
    }

    // MediaPipe VIDEO mode requires strictly monotonically increasing timestamps
    const safeTs = Math.max(this.lastTimestampMs + 1, Math.round(timestampMs));
    this.lastTimestampMs = safeTs;

    let result;
    try {
      result = this.segmenter.segmentForVideo(sourceCanvas, safeTs);
    } catch {
      return null;
    }

    try {
      const masks = result.confidenceMasks;
      if (!masks || masks.length === 0) return null;

      // Binary selfie_segmenter_landscape outputs [person]; multiclass/2-class outputs person at index 1
      const labels = this.segmenter.getLabels?.() || [];
      let personIdx = 0;
      if (masks.length > 1) {
        const namedIdx = labels.findIndex((l) => l.toLowerCase().includes("person"));
        personIdx = namedIdx >= 0 ? namedIdx : 1;
      }

      const personMask = masks[personIdx];
      const mw = personMask.width;
      const mh = personMask.height;
      const probs = personMask.getAsFloat32Array();
      if (!mw || !mh || !probs || probs.length < mw * mh) return null;

      if (this.maskCanvas.width !== mw || this.maskCanvas.height !== mh) {
        this.maskCanvas.width = mw;
        this.maskCanvas.height = mh;
        this.edgeCanvas.width = mw;
        this.edgeCanvas.height = mh;
        this.maskImageData = this.maskCtx.createImageData(mw, mh);
        this.edgeImageData = this.edgeCtx.createImageData(mw, mh);
        this.alphaGrid = new Uint8Array(mw * mh);
      }

      const mData = this.maskImageData!.data;
      const eData = this.edgeImageData!.data;
      const alphas = this.alphaGrid!;
      const total = mw * mh;

      // Smooth soft-ramp threshold eliminates jagged edges and background speckle
      let fgCount = 0;
      for (let i = 0; i < total; i += 1) {
        const p = probs[i];
        let a = 0;
        if (p >= 0.68) {
          a = 255;
        } else if (p > 0.36) {
          const t = (p - 0.36) / (0.68 - 0.36);
          // Smoothstep for natural anti-aliased hair/shoulder edges
          a = Math.round(t * t * (3 - 2 * t) * 255);
        }
        alphas[i] = a;
        if (a > 120) fgCount += 1;

        const o = i * 4;
        mData[o] = 255;
        mData[o + 1] = 255;
        mData[o + 2] = 255;
        mData[o + 3] = a;
      }

      // Extract crisp silhouette contour where foreground borders background
      for (let y = 0; y < mh; y += 1) {
        const row = y * mw;
        for (let x = 0; x < mw; x += 1) {
          const idx = row + x;
          const o = idx * 4;
          const isFg = alphas[idx] > 128;
          let isEdge = false;
          if (isFg) {
            if (x === 0 || x === mw - 1 || y === 0 || y === mh - 1) {
              isEdge = true;
            } else if (
              alphas[idx - 1] <= 128 ||
              alphas[idx + 1] <= 128 ||
              alphas[idx - mw] <= 128 ||
              alphas[idx + mw] <= 128
            ) {
              isEdge = true;
            }
          }
          eData[o] = 255;
          eData[o + 1] = 255;
          eData[o + 2] = 255;
          eData[o + 3] = isEdge ? 255 : 0;
        }
      }

      this.maskCtx.putImageData(this.maskImageData!, 0, 0);
      this.edgeCtx.putImageData(this.edgeImageData!, 0, 0);

      return {
        maskCanvas: this.maskCanvas,
        edgeCanvas: this.edgeCanvas,
        width: mw,
        height: mh,
        hasForeground: fgCount > Math.round(total * 0.008),
      };
    } finally {
      if (result.confidenceMasks) {
        for (const m of result.confidenceMasks) {
          m.close();
        }
      }
      if (result.categoryMask) {
        result.categoryMask.close();
      }
      result.close();
    }
  }

  public dispose(): void {
    try {
      this.segmenter?.close();
    } catch {
      // Ignore close errors during unmount
    }
    this.segmenter = null;
    this.ready = false;
    this.initPromise = null;
  }
}
